use crate::*;

#[derive(Clone, Copy)]
pub struct Activation<'a> {
    pub lower: i32,
    pub correction: &'a [i32],
}
#[derive(Clone, Copy)]
pub struct Mlp<'a> {
    pub up: Projection<'a>,
    pub gate: Option<Projection<'a>>,
    pub down: Projection<'a>,
    pub activation: Activation<'a>,
}

pub(crate) struct ActivationTable<'a> {
    pub(crate) values: &'a [i32],
    pub(crate) low: i64,
    pub(crate) symmetric: bool,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Feed {
    pub(crate) up: Rounded,
    pub(crate) gate: Option<Rounded>,
    pub(crate) product: Option<Rounded>,
    #[serde(with = "trace_array")]
    pub(crate) activated: Option<Vec<i32>>,
    pub(crate) key: Lookup,
    pub(crate) slots: Vec<Slot>,
    pub(crate) output: Rounded,
}

impl<'a> ActivationTable<'a> {
    pub(crate) fn new(p: Activation<'a>) -> Result<Self> {
        // Each entry covers one integer, except the clamped endpoints.
        // The last entry also covers i32::MAX.
        if p.correction.iter().enumerate().any(|(i, &c)| {
            let lower = if i == 0 {
                i64::from(i32::MIN)
            } else {
                i64::from(p.lower) + i as i64
            };
            let upper = if i + 1 == p.correction.len() {
                i64::from(i32::MAX)
            } else {
                (i64::from(p.lower) + i as i64).min(i64::from(i32::MAX))
            };
            lower <= upper && upper.max(0) + i64::from(c) > i64::from(i32::MAX)
        }) {
            return Err("activation exceeds i32");
        }
        let half = p.correction.len() / 2;
        let low = i64::from(p.lower);
        let symmetric = half > 1
            && low == -(half as i64)
            && p.correction.first() == p.correction.last()
            && (1..half).all(|i| p.correction[half - i] == p.correction[half + i]);
        let values = if symmetric {
            &p.correction[half..]
        } else {
            p.correction
        };
        if values.len() < 2 || !values.len().is_power_of_two() {
            return Err("invalid activation table");
        }
        Ok(Self {
            values,
            low,
            symmetric,
        })
    }
    pub(crate) fn code(&self, x: i32) -> (usize, [i64; 4]) {
        let (x, sign) = (i64::from(x), i64::from(x >= 0));
        let last = self.values.len() as i64 - 1;
        if self.symmetric {
            let i = x.abs().min(last);
            (i as usize, [sign, 0, 0, x.abs() - i])
        } else {
            let address = x - self.low;
            let i = address.clamp(0, last);
            (
                i as usize,
                [sign, x.abs(), (i - address).max(0), (address - i).max(0)],
            )
        }
    }
}

pub(crate) fn bounded_gate(
    p: NormalizationParameters<'_>,
    gate: Projection<'_>,
    bits: u32,
) -> bool {
    let width = p.gain.len();
    if p.centered()
        || !(1..=1 << 20).contains(&width)
        || p.bias.len() != width
        || gate.weights.len() != width.saturating_mul(gate.bias.len())
    {
        return false;
    }
    let Some(q) = p.narrowed(bits) else {
        return false;
    };
    let scale = 1u128 << bits;
    gate.weights
        .chunks_exact(width)
        .zip(gate.bias)
        .all(|(row, &b)| {
            let moments = row.iter().zip(p.gain).zip(p.bias).try_fold(
                (0u128, 0u128),
                |(sq, error), ((&w, &g), &c)| {
                    let w = u128::from(w.unsigned_abs());
                    let wg = (w * u128::from(g.unsigned_abs())).div_ceil(scale);
                    Some((
                        sq.checked_add(wg * wg)?,
                        error + w * (u128::from(c.unsigned_abs()) + 1),
                    ))
                },
            );
            moments.is_some_and(|(sq, e)| {
                (q * ceil_sqrt(sq) + e).div_ceil(scale) + u128::from(b.unsigned_abs())
                    <= i32::MAX as u128
            })
        })
}

impl Feed {
    pub(crate) fn record(
        a: &mut Advice,
        s: Shape,
        bits: u32,
        m: Mlp<'_>,
        x: Option<&[i32]>,
        bounded: bool,
    ) -> Result<Self> {
        let up = Rounded::apply(a, s, bits, m.up, x, true)?;
        let gate = m
            .gate
            .map(|p| Rounded::apply(a, s, bits, p, x, !bounded))
            .transpose()?;
        let s = up.shape;
        let input = gate.as_ref().unwrap_or(&up);
        if input.shape != s {
            return Err("invalid gated MLP size");
        }
        let input = input.values();
        let table = ActivationTable::new(m.activation)?;
        let code = input.map(|x| {
            let at = |i| s.index(i).map_or(0, |j| table.code(x[j]).0 as u32);
            (0..s.len()).map(at).collect::<Vec<_>>()
        });
        let key = Lookup::record(a, s, table.values.len(), |i| code.as_ref().unwrap()[i])?;
        let n = u8::from(!table.symmetric);
        let widths = [1, 32 * n, 33 * n, 33].map(Width::Unsigned);
        let slots = a
            .columns(s, widths, |i, j| {
                i128::from(table.code(input.unwrap()[j]).1[i])
            })?
            .to_vec();
        let activated = input
            .map(|x| {
                x.iter()
                    .map(|&v| {
                        v.max(0)
                            .checked_add(table.values[table.code(v).0])
                            .ok_or("activation exceeds i32")
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let (product, activated) = if gate.is_some() {
            let witness = activated
                .as_ref()
                .zip(up.output.as_ref())
                .map(|(g, x)| {
                    Rounded::rounded(s, bits, |r, c| {
                        let i = r * s.cols + c;
                        i128::from(g[i]) * i128::from(x[i])
                    })
                })
                .transpose()?;
            (Some(Rounded::record(a, s, bits, true, witness)?), None)
        } else {
            (None, activated)
        };
        let inputs = product
            .as_ref()
            .map_or(activated.as_deref(), Rounded::values);
        let output = Rounded::apply(a, s, bits, m.down, inputs, true)?;
        Ok(Self {
            up,
            gate,
            product,
            activated,
            key,
            slots,
            output,
        })
    }

    pub(crate) fn reverse<'a>(
        &self,
        io: &mut Channel<'_, '_>,
        r: &mut Requests,
        reads: &mut Reads<'a>,
        m: Mlp<'a>,
        s: Shape,
        x: Option<&[i32]>,
        out: Evaluation,
    ) -> Result<Vec<Evaluation>> {
        let shape = self.up.shape;
        let bits = self.up.bits;
        let y = self
            .product
            .as_ref()
            .map_or(self.activated.as_deref(), Rounded::values);
        let mut q = projections(io, r, shape, bits, &[(&self.output, m.down, out)], y)?.remove(0);
        if let Some(w) = &self.product {
            q.value = w.raw(io, r, &q)?;
        }
        let a = ActivationTable::new(m.activation)?;
        let n = shape.len();
        let gated = self.gate.is_some();
        let draw = io.draw(shape.vars() + 4)?;
        let (spot, mix) = draw.split_at(shape.vars());
        let one = F::one();
        let last = F::from_u64((a.values.len() - 1) as u64);
        let expression = |v: &[F]| {
            let &[x, index, t, sign, abs, low, high, mask, output, spot, up] = v else {
                unreachable!()
            };
            let magnitude = if a.symmetric { index + high } else { abs };
            let signed = x - (sign + sign - one) * magnitude;
            let upper = high * (last - index);
            let clamp = if a.symmetric {
                mix[1] * upper
            } else {
                mix[1] * (x - F::from_i64(a.low) - index + low - high)
                    + mix[2] * low * index
                    + mix[3] * upper
            };
            let factor = if gated { up } else { one };
            mask * (output * (sign * magnitude + t) * factor + spot * (mix[0] * signed + clamp))
        };
        let advice = io.advice();
        let (end, values) = io.fold(
            statement(q.value, shape.vars(), if gated { 5 } else { 4 }),
            &[0, 1, 2, 3, 4, 5, 6, 10],
            || {
                let x = self.gate.as_ref().unwrap_or(&self.up).values().unwrap();
                let code = |i| self.key.code(advice.unwrap(), i);
                let table = &a;
                let mut columns = vec![
                    Column::read(n, move |i| shape.value(x, i)),
                    Column::read(n, move |i| F::from_u64(code(i) as u64)),
                    Column::read(n, move |i| F::from_i32(table.values[code(i)])),
                ];
                columns.extend((0..4).map(|j| {
                    Column::read(n, move |i| {
                        shape
                            .index(i)
                            .map_or(F::zero(), |i| F::from_i64(table.code(x[i]).1[j]))
                    })
                }));
                columns.extend([
                    Column::read(n, |i| F::from_bool(shape.index(i).is_some())),
                    Column::repeat(n, 1, basis(&q.point)),
                    Column::repeat(n, 1, basis(spot)),
                    Column::read(n, |i| shape.value(self.up.values().unwrap(), i)),
                ]);
                columns
            },
            expression,
        )?;
        let [g, index, t, sign, abs, low, high, up]: [F; 8] = values.try_into().unwrap();
        let point = end.challenges;
        let public = [
            g,
            index,
            t,
            sign,
            abs,
            low,
            high,
            shape.active(&point),
            same_point(&q.point, &point),
            same_point(spot, &point),
            up,
        ];
        if expression(&public) != end.output_claim {
            return Err("invalid terminal activation");
        }
        for (&slot, x) in self.slots.iter().zip([sign, abs, low, high]) {
            ask(r, slot, &point, x);
        }
        reads.push(TableRead {
            table: Table::Activation(a.values),
            key: self.key.clone(),
            point: point.clone(),
            values: [index, t, F::zero()],
        });
        let mut prove = |claims: &[_]| projections(io, r, s, bits, claims, x);
        let gate = self
            .gate
            .as_ref()
            .zip(m.gate)
            .map(|(w, p)| (w, p, at(&point, g)));
        let value = if gate.is_some() { up } else { g };
        let up = (&self.up, m.up, Evaluation { point, value });
        match gate {
            Some(gate) => prove(&[gate, up]),
            None => prove(&[up]),
        }
    }
}
