//! Fixed-table activation and normalization constraints.

use std::sync::Arc;

use jolt_poly::MultilinearPoly;
use jolt_transcript::Transcript;

use crate::protocol::{
    lookup::{Addresses, Batches, Lookup, Read, Table},
    pcs::{bind_i32, Advice, Kind, Layout, Opening, Part, Slot},
    range::{Range, Ranges, I32},
    session::{instance, query_column, query_weight, Claim, Column, ProofField, Session},
    tensor::{dot, eq, weights, Shape},
    Result,
};

#[derive(Clone, Copy)]
pub struct Activation<'a> {
    pub lower: i32,
    pub correction: &'a [i32],
}

pub(crate) struct Activate<'a> {
    shape: Shape,
    table: Activation<'a>,
    proof: ActivationProof,
    lookup: Lookup,
}

enum ActivationProof {
    Direct(Box<[i32]>),
    Clamp { ranges: Ranges, sign: Slot },
}

pub(crate) struct ActivationTrace<F> {
    pub(crate) output: Vec<i32>,
    indices: Arc<Addresses>,
    clamp: Option<ClampTrace<F>>,
}

struct ClampTrace<F> {
    columns: [Vec<F>; 5],
    signs: Arc<Vec<u8>>,
}

impl<'a> Activate<'a> {
    pub(crate) fn new(
        layout: &mut Layout,
        shape: Shape,
        table: Activation<'a>,
        input_bound: Option<u128>,
    ) -> Result<Self> {
        let lookup = Lookup::new(layout, shape.vars(), table.correction.len())?;
        let upper = i64::from(table.lower) + (table.correction.len() - 1) as i64;
        if upper > i64::from(i32::MAX) {
            return Err("invalid activation bounds");
        }
        for (i, &correction) in table.correction.iter().enumerate() {
            let right = if i + 1 == table.correction.len() {
                i64::from(i32::MAX)
            } else {
                i64::from(table.lower) + i as i64
            };
            if i32::try_from(right.max(0) + i64::from(correction)).is_err() {
                return Err("activation exceeds i32");
            }
        }
        let direct = input_bound
            .filter(|&bound| {
                i128::from(table.lower) <= -(bound as i128) && bound as i128 <= i128::from(upper)
            })
            .and_then(|_| {
                table
                    .correction
                    .iter()
                    .enumerate()
                    .map(|(index, &correction)| {
                        let input = i64::from(table.lower) + index as i64;
                        i32::try_from(input.max(0) + i64::from(correction))
                    })
                    .collect::<std::result::Result<Box<[_]>, _>>()
                    .ok()
            });
        let proof = match direct {
            Some(values) => ActivationProof::Direct(values),
            None => ActivationProof::Clamp {
                ranges: Ranges::new(layout, shape, [Range::unsigned(32); 2])?,
                sign: layout.add(shape.vars(), Kind::Bits { planes: 1 })?,
            },
        };
        Ok(Self {
            shape,
            table,
            proof,
            lookup,
        })
    }

    pub(crate) fn bind(&self, t: &mut impl Transcript) {
        t.append(&(i64::from(self.table.lower) as u64));
        bind_i32(t, self.table.correction);
        t.append(&u64::from(matches!(self.proof, ActivationProof::Direct(_))));
    }

    pub(crate) fn execute<F: ProofField>(
        &self,
        x: &[i32],
        a: &mut Advice,
    ) -> Result<ActivationTrace<F>> {
        self.shape.check(x)?;
        let lower = i64::from(self.table.lower);
        let upper = lower + (self.table.correction.len() - 1) as i64;
        let (ranges, sign) = match &self.proof {
            ActivationProof::Direct(table) => {
                let zero = (-lower) as u32;
                let stride = self.shape.width.next_power_of_two();
                let mut indices = vec![zero; 1 << self.shape.vars()];
                let mut output = Vec::with_capacity(x.len());
                for (row, input) in x.chunks_exact(self.shape.width).enumerate() {
                    for (col, &value) in input.iter().enumerate() {
                        let index = usize::try_from(i64::from(value) - lower)
                            .map_err(|_| "activation input below table")?;
                        output.push(*table.get(index).ok_or("activation input above table")?);
                        indices[row * stride + col] = index as u32;
                    }
                }
                let indices = Arc::new(Addresses::Words(indices));
                self.lookup.record(a, Arc::clone(&indices))?;
                return Ok(ActivationTrace {
                    output,
                    indices,
                    clamp: None,
                });
            }
            ActivationProof::Clamp { ranges, sign } => (ranges, *sign),
        };
        let mut output = Vec::new();
        let mut magnitude = Vec::new();
        let mut excess = Vec::new();
        let mut indices = Vec::new();
        let mut columns: [Vec<F>; 5] = std::array::from_fn(|_| Vec::new());
        let mut signs = Vec::with_capacity(1 << self.shape.vars());
        let stride = self.shape.width.next_power_of_two();
        for (i, x) in self.shape.padded(x, 0, i64::from).into_iter().enumerate() {
            let index = x.clamp(lower, upper) - lower;
            let correction = i64::from(self.table.correction[index as usize]);
            let outside = (x - upper).max(0) + (lower - x).max(0);
            indices.push(index as u32);
            let real = i / stride < self.shape.rows && i % stride < self.shape.width;
            signs.push(u8::from(real && x >= 0));
            let values = [x, index, correction, x.abs(), outside];
            for (c, v) in columns.iter_mut().zip(values) {
                c.push(F::from_i64(v));
            }
            if real {
                output
                    .push(i32::try_from(x.max(0) + correction).map_err(|_| "activation overflow")?);
                magnitude.push(i128::from(x.abs()));
                excess.push(i128::from(outside));
            }
        }
        // Padded cells are outside the output domain, but their clamp equation still holds.
        // Their excess must be zero for the chosen table's domain around input zero.
        if lower > 0 || upper < 0 {
            return Err("activation domain must contain zero");
        }
        ranges.record(a, &[&magnitude, &excess])?;
        let signs = Arc::new(signs);
        a.put(sign, Part::Digits(Arc::clone(&signs)))?;
        let indices = Arc::new(Addresses::Words(indices));
        self.lookup.record(a, Arc::clone(&indices))?;
        Ok(ActivationTrace {
            output,
            indices,
            clamp: Some(ClampTrace { columns, signs }),
        })
    }

    pub(crate) fn reverse<'s, 'w, F: ProofField>(
        &'s self,
        q: Claim<F>,
        trace: impl Fn() -> &'w ActivationTrace<F> + Sync,
        io: &mut Session<'_, '_, F>,

        lookups: &mut Batches<'s, 'w, F>,
    ) -> Result<Claim<F>> {
        let (ranges, sign) = match &self.proof {
            ActivationProof::Direct(table) => {
                let (row, col) = q.point.split_at(self.shape.row_vars());
                let rows = weights(row);
                let cols = weights(col);
                let active = rows.iter().take(self.shape.rows).copied().sum::<F>()
                    * cols.iter().take(self.shape.width).copied().sum::<F>();
                let [address] = io.values(|| {
                    [dot(
                        (0..rows.len()).map(|row| {
                            dot(
                                (0..cols.len()).map(|col| {
                                    F::from_u64(u64::from(
                                        trace().indices.get(row * cols.len() + col),
                                    ))
                                }),
                                cols.iter().copied(),
                            )
                        }),
                        rows.iter().copied(),
                    )]
                })?;
                // Tensor claims have zero padding; the table evaluates padded
                // cells at input zero, which can have a nonzero table output.
                let at_zero = table[(-i64::from(self.table.lower)) as usize];
                let output = q.value + (F::one() - active) * F::from_i32(at_zero);
                let claim = Claim {
                    point: q.point.clone(),
                    value: address + F::from_i32(self.table.lower),
                };
                lookups.push(
                    &[Table::Slice(table)],
                    &self.lookup,
                    Read {
                        cell: q.point,
                        address,
                        output: Box::new([output]),
                        witness: io.proving().then(|| trace().indices.as_ref()),
                    },
                );
                return Ok(claim);
            }
            ActivationProof::Clamp { ranges, sign } => (ranges, *sign),
        };
        let vars = self.shape.vars();
        io.pow(vars + 3)?;
        let mix = io.challenge(3)?;
        let random = io.challenge(vars)?;
        let lower = F::from_i32(self.table.lower);
        let last = F::from_u64((self.table.correction.len() - 1) as u64);
        let clamp = |v: &[F]| {
            dot(
                [
                    last * (v[0] - v[1] - lower) - v[5] * (v[1] + v[1] - last),
                    v[5] * v[1] * (v[1] - last),
                    v[0] - (v[4] + v[4] - F::one()) * v[3],
                ],
                mix.iter().copied(),
            )
        };
        let active = self.shape.padded(
            &vec![true; self.shape.rows * self.shape.width],
            F::zero(),
            F::from_bool,
        );
        let (point, v) = io.relation(
            instance(q.value, vars, 4),
            || {
                let trace = trace().clamp.as_ref().expect("activation clamp witness");
                let [x, a, c, m, e] = &trace.columns;
                [
                    Column::borrowed(x),
                    Column::borrowed(a),
                    Column::borrowed(c),
                    Column::borrowed(m),
                    Column::Bits(&trace.signs, 1),
                    Column::borrowed(e),
                    Column::borrowed(&active),
                    Column::equality(&q.point),
                    Column::equality(&random),
                ]
            },
            |v| v[6] * v[7] * (v[4] * v[3] + v[2]) + v[8] * clamp(v),
            |p, v: &[F; 6]| {
                active.as_slice().evaluate(p) * eq(&q.point, p) * (v[4] * v[3] + v[2])
                    + eq(&random, p) * clamp(v)
            },
        )?;
        ranges.check(&[(&point, [v[3], v[5]])], io)?;
        io.openings.push(Opening::new(
            sign,
            Claim {
                point: point.clone(),
                value: v[4],
            },
        ));
        lookups.push(
            &[Table::Slice(self.table.correction)],
            &self.lookup,
            Read {
                cell: point.clone(),
                address: v[1],
                output: Box::new([v[2]]),
                witness: io.proving().then(|| trace().indices.as_ref()),
            },
        );
        Ok(Claim { point, value: v[0] })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NormalizationKind {
    Layer,
    Rms,
}

impl NormalizationKind {
    fn stats(self) -> usize {
        if self == Self::Layer {
            9
        } else {
            6
        }
    }
}

#[derive(Clone, Copy)]
pub struct NormalizationParameters<'a> {
    pub kind: NormalizationKind,
    pub gain: &'a [i32],
    pub bias: &'a [i32],
    /// Epsilon quantized in the same units as the variance.
    pub epsilon_variance_units: i64,
}

impl NormalizationParameters<'_> {
    pub(crate) fn output_bound(self, width: usize, bits: u8) -> Option<u128> {
        let min_dev = u128::try_from(self.epsilon_variance_units).ok()?.isqrt();
        if min_dev == 0 {
            return None;
        }
        // Sum of centered squares is below width * (dev + 1)^2.
        let width = width as u128;
        let root = width.isqrt();
        let root = root + u128::from(root * root < width);
        let scale = 1u128 << bits;
        let centered = (root * scale * (min_dev + 1)).div_ceil(min_dev);
        self.gain
            .iter()
            .zip(self.bias)
            .map(|(&gain, &bias)| {
                (centered * u128::from(gain.unsigned_abs())).div_ceil(scale)
                    + u128::from(bias.unsigned_abs())
            })
            .max()
            .map(|bound| bound.min(1 << 31))
    }
}

pub(crate) struct Norm<'a> {
    shape: Shape,
    bits: usize,
    p: NormalizationParameters<'a>,
    rows: Ranges,
    cells: Ranges,
}

pub(crate) struct NormTrace<F> {
    pub(crate) output: Vec<i32>,
    rows: [Vec<F>; 9],
    cells: [Vec<F>; 5],
}

impl<'a> Norm<'a> {
    pub(crate) fn new(
        layout: &mut Layout,
        shape: Shape,
        bits: usize,
        p: NormalizationParameters<'a>,
    ) -> Result<Self> {
        if bits > 15
            || p.gain.len() != shape.width
            || p.bias.len() != shape.width
            || p.epsilon_variance_units <= 0
            || shape.width > 1 << 30
        {
            return Err("invalid normalization parameters");
        }
        let u = Range::unsigned;
        let rem = u(shape.width.next_power_of_two().ilog2().max(1) as usize);
        let row = Shape::new(shape.rows, 1)?;
        let ranges = [u(65), rem, rem, u(33), u(34), u(34), I32, rem, rem];
        let rows = Ranges::new(layout, row, &ranges[..p.kind.stats()])?;
        let cells = Ranges::new(
            layout,
            shape,
            [Range::signed(49), I32, u(33), u(33), u(bits)],
        )?;
        Ok(Self {
            shape,
            bits,
            p,
            rows,
            cells,
        })
    }

    pub(crate) fn bind(&self, t: &mut impl Transcript) {
        t.append(&(self.p.epsilon_variance_units as u64));
        t.append(&u64::from(self.p.kind == NormalizationKind::Rms));
        bind_i32(t, self.p.gain);
        bind_i32(t, self.p.bias);
    }

    pub(crate) fn execute<F: ProofField>(
        &self,
        input: &[i32],
        advice: &mut Advice,
    ) -> Result<NormTrace<F>> {
        let shape = self.shape;
        shape.check(input)?;
        let width = shape.width as i128;
        let scale = 1i128 << self.bits;
        let mut rows: [Vec<i128>; 9] = std::array::from_fn(|_| Vec::new());
        let mut cells: [Vec<i128>; 5] = std::array::from_fn(|_| Vec::new());
        let mut output = Vec::with_capacity(input.len());
        let layer = self.p.kind == NormalizationKind::Layer;
        for row in input.chunks_exact(shape.width) {
            let (mean, mrem) = if layer {
                let sum: i128 = row.iter().copied().map(i128::from).sum();
                (sum.div_euclid(width), sum.rem_euclid(width))
            } else {
                (0, 0)
            };
            let squares: i128 = row.iter().map(|&x| (i128::from(x) - mean).pow(2)).sum();
            let var = squares.div_euclid(width) + i128::from(self.p.epsilon_variance_units);
            let vrem = squares.rem_euclid(width);
            let dev = var.isqrt();
            let root = var - dev * dev;
            let stats = [
                var,
                vrem,
                width - 1 - vrem,
                dev,
                root,
                2 * dev - root,
                mean,
                mrem,
                width - 1 - mrem,
            ];
            for (column, &v) in rows.iter_mut().zip(&stats[..self.p.kind.stats()]) {
                column.push(v);
            }
            for (i, &x) in row.iter().enumerate() {
                let x = (i128::from(x) - mean) * scale;
                let z = x.div_euclid(dev);
                let rem = x.rem_euclid(dev);
                let affine = z * i128::from(self.p.gain[i]);
                let y = affine.div_euclid(scale) + i128::from(self.p.bias[i]);
                output.push(i32::try_from(y).map_err(|_| "normalization overflow")?);
                for (c, v) in
                    cells
                        .iter_mut()
                        .zip([z, y, rem, dev - 1 - rem, affine.rem_euclid(scale)])
                {
                    c.push(v);
                }
            }
        }
        self.rows.record(
            advice,
            &rows.each_ref().map(Vec::as_slice)[..self.p.kind.stats()],
        )?;
        self.cells
            .record(advice, &cells.each_ref().map(Vec::as_slice))?;
        Ok(NormTrace {
            output,
            rows: rows.map(|v| {
                if v.is_empty() {
                    Vec::new()
                } else {
                    Shape {
                        rows: shape.rows,
                        width: 1,
                    }
                    .padded(&v, F::zero(), F::from_i128)
                }
            }),
            cells: cells.map(|v| shape.padded(&v, F::zero(), F::from_i128)),
        })
    }

    pub(crate) fn reverse<'w, F: ProofField>(
        &self,
        claims: &[Claim<F>],
        trace: impl Fn() -> (&'w [i32], &'w NormTrace<F>),
        io: &mut Session<'_, '_, F>,
    ) -> Result<Claim<F>> {
        let shape = self.shape;
        let (row_vars, vars) = (shape.row_vars(), shape.vars());
        let (rows, width) = (1 << row_vars, shape.width.next_power_of_two());
        let scale = F::from_u64(1 << self.bits);
        let w = F::from_u64(shape.width as u64);
        let epsilon = F::from_i64(self.p.epsilon_variance_units);
        let stats = self.p.kind.stats();
        let checks = stats - 2;
        io.pow(row_vars + vars + checks + 3 + claims.len())?;
        let mix = io.challenge(checks + 3)?;
        let row_query = io.challenge(row_vars)?;
        let query = io.challenge(vars)?;
        let batch = io.challenge(claims.len())?;
        let active_col: Vec<_> = (0..width).map(|i| F::from_bool(i < shape.width)).collect();
        let first: Vec<_> = (0..width).map(|i| F::from_bool(i == 0)).collect();
        let row_mask: Vec<_> = (0..rows).map(|i| F::from_bool(i < shape.rows)).collect();
        let mask: Vec<_> = weights(&row_query)
            .into_iter()
            .zip(&row_mask)
            .map(|(q, &r)| q * r)
            .collect();
        let padded = |values| {
            Shape {
                rows: 1,
                width: shape.width,
            }
            .padded(values, F::zero(), F::from_i32)
        };
        let (gain, bias) = (padded(self.p.gain), padded(self.p.bias));
        // Batch the zero-sum moment constraints and affine relation with independent challenges.
        // Both reductions then use the same input and row-statistic evaluations.
        let expression = |values: &[F]| {
            let [x, a, first, m, gain, bias, active, output, eq, z, y, rem, gap, arem]: [F; 14] =
                values[..14].try_into().expect("normalization columns");
            let r = &values[14..];
            let [var, vr, vg, dev, rt, rg]: [F; 6] =
                r[..6].try_into().expect("normalization statistics");
            let (centered, mean_check) = if stats == 9 {
                let [mean, rem, gap]: [F; 3] = r[6..9].try_into().expect("mean statistics");
                (
                    x - mean,
                    mix[4] * (a * x - first * (w * mean + rem))
                        + mix[5] * first * (rem + gap - w + F::one()),
                )
            } else {
                (x, F::zero())
            };
            let moments = [
                a * centered * centered - first * (w * (var - epsilon) + vr),
                first * (vr + vg - w + F::one()),
                first * (var - dev * dev - rt),
                first * (dev + dev - rt - rg),
            ];
            let affine = [
                scale * centered - dev * z - rem,
                dev - F::one() - rem - gap,
                gain * z - scale * (y - bias) - arem,
            ];
            m * (mean_check + dot(moments, mix.iter().copied()))
                + active * (output * y + eq * dot(affine, mix[checks..].iter().copied()))
        };
        let sum = dot(claims.iter().map(|q| q.value), batch.iter().copied());
        let (end, [x, cs @ ..]) = io.fold(
            instance(sum, vars, 4),
            || {
                let (input, trace) = trace();
                let col = |v| Column::repeat(v, rows);
                let row = |v| Column::rows(v, width);
                let mut cols = vec![
                    Column::integer(input, shape),
                    col(active_col.as_slice().into()),
                    col(first.as_slice().into()),
                    row(mask.as_slice().into()),
                    col(gain.as_slice().into()),
                    col(bias.as_slice().into()),
                    Column::owned(
                        row_mask
                            .iter()
                            .flat_map(|&r| active_col.iter().map(move |&c| r * c))
                            .collect(),
                    ),
                    Column::owned(query_column(claims, &batch)),
                    Column::equality(&query),
                ];
                cols.extend(trace.cells.iter().map(|c| Column::borrowed(c)));
                cols.extend(trace.rows[..stats].iter().map(|r| row(r.as_slice().into())));
                cols
            },
            [0, 9, 10, 11, 12, 13],
            expression,
        )?;
        let p = &end.challenges;
        let (r, c) = p.split_at(row_vars);
        let rs: [F; 9] = io.values_prefix(stats, || {
            std::array::from_fn(|i| {
                if i < stats {
                    trace().1.rows[i].as_slice().evaluate(r)
                } else {
                    F::zero()
                }
            })
        })?;
        io.check_value(&end, || {
            let a = active_col.as_slice().evaluate(c);
            let mut values = [
                x,
                a,
                first.as_slice().evaluate(c),
                mask.as_slice().evaluate(r),
                gain.as_slice().evaluate(c),
                bias.as_slice().evaluate(c),
                row_mask.as_slice().evaluate(r) * a,
                query_weight(claims, &batch, p),
                eq(&query, p),
            ]
            .to_vec();
            values.extend(cs);
            values.extend(&rs[..stats]);
            expression(&values)
        })?;
        self.rows.check(&[(r, &rs[..stats])], io)?;
        self.cells.check(&[(p, cs)], io)?;
        Ok(Claim {
            point: end.challenges,
            value: x,
        })
    }
}

#[cfg(all(test))]
mod tests {
    use super::*;

    #[test]
    fn normalization_uses_epsilon_in_variance_units() {
        let shape = Shape::new(1, 2).unwrap();
        for kind in [NormalizationKind::Layer, NormalizationKind::Rms] {
            let mut layout = Layout::default();
            let norm = Norm::new(
                &mut layout,
                shape,
                14,
                NormalizationParameters {
                    kind,
                    gain: &[1 << 14; 2],
                    bias: &[0; 2],
                    epsilon_variance_units: 268,
                },
            )
            .unwrap();
            let trace = norm
                .execute::<jolt_akita::AkitaField>(&[1, -1], &mut layout.witness())
                .unwrap();
            // The integer deviation is floor(sqrt(1 + 268)) = 16.
            assert_eq!(trace.output, [1024, -1024]);
        }
    }
}

#[cfg(test)]
mod bounds_tests {
    use super::*;

    #[test]
    fn rejects_positive_saturated_activation_correction() {
        let mut layout = Layout::default();
        assert!(Activate::new(
            &mut layout,
            Shape { rows: 1, width: 1 },
            Activation {
                lower: -1,
                correction: &[0, 1]
            },
            None
        )
        .is_err());
        assert!(Activate::new(
            &mut Layout::default(),
            Shape { rows: 1, width: 1 },
            Activation {
                lower: -1,
                correction: &[0, 0]
            },
            None
        )
        .is_ok());
    }
}
