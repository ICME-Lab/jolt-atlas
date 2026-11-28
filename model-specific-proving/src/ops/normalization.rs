use crate::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NormalizationKind {
    Layer,
    Rms,
}
#[derive(Clone, Copy)]
pub struct NormalizationParameters<'a> {
    pub kind: NormalizationKind,
    pub gain: &'a [i32],
    pub bias: &'a [i32],
    pub epsilon_variance_units: i64,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Normalized {
    pub(crate) shape: Shape,
    pub(crate) bits: u32,
    #[serde(with = "trace_array")]
    pub(crate) values: Option<Vec<i32>>,
    #[serde(with = "trace_array")]
    pub(crate) quotients: Option<Vec<i64>>,
    #[serde(with = "trace_array")]
    pub(crate) rows: Option<Vec<[i128; 9]>>,
    pub(crate) slots: Vec<Slot>,
}

impl NormalizationParameters<'_> {
    pub(crate) fn centered(self) -> bool {
        self.kind == NormalizationKind::Layer
    }
    pub(crate) fn narrowed(self, bits: u32) -> Option<u128> {
        let root = u128::try_from(self.epsilon_variance_units).ok()?.isqrt();
        (root != 0).then(|| {
            ceil_sqrt(self.gain.len() as u128) * (((1u128 << bits) * (root + 1)).div_ceil(root) + 1)
        })
    }
}

pub(crate) fn ceil_sqrt(n: u128) -> u128 {
    let r = n.isqrt();
    r + u128::from(r * r < n)
}

impl Normalized {
    pub(crate) fn record(
        a: &mut Advice,
        s: Shape,
        bits: u32,
        p: NormalizationParameters<'_>,
        x: Option<&[i32]>,
    ) -> Result<Self> {
        if p.gain.len() != s.cols
            || p.bias.len() != s.cols
            || p.epsilon_variance_units <= 0
            || x.is_some_and(|x| x.len() != s.cells())
        {
            return Err("invalid normalization parameters");
        }
        let mut w = Self {
            shape: s,
            bits,
            values: None,
            quotients: None,
            rows: None,
            slots: Vec::new(),
        };
        if let Some(x) = x {
            let mut values = Vec::with_capacity(x.len());
            let mut qs = Vec::with_capacity(x.len());
            let mut stats = Vec::with_capacity(s.rows);
            let n = s.cols as i128;
            for row in x.chunks_exact(s.cols) {
                let sum = if p.centered() {
                    row.iter().map(|&v| i128::from(v)).sum::<i128>()
                } else {
                    0
                };
                let (mean, mr) = (sum.div_euclid(n), sum.rem_euclid(n));
                let square: i128 = row.iter().map(|&v| (i128::from(v) - mean).pow(2)).sum();
                let var = square / n + i128::from(p.epsilon_variance_units);
                let vr = square % n;
                let root = var.isqrt();
                let err = var - root * root;
                stats.push([
                    var,
                    vr,
                    n - 1 - vr,
                    root,
                    err,
                    2 * root - err,
                    mean,
                    mr,
                    n - 1 - mr,
                ]);
                for ((&value, &gain), &bias) in row.iter().zip(p.gain).zip(p.bias) {
                    let q = ((i128::from(value) - mean) << bits).div_euclid(root);
                    let y = ((q * i128::from(gain)) >> bits) + i128::from(bias);
                    values.push(i32::try_from(y).map_err(|_| "normalization exceeds i32")?);
                    qs.push(i64::try_from(q).map_err(|_| "normalization quotient exceeds i64")?);
                }
            }
            (w.values, w.quotients, w.rows) = (Some(values), Some(qs), Some(stats));
        }
        use Width::*;
        let remainder = Unsigned(s.stride().ilog2() as u8);
        let gap = Unsigned(33);
        let cell_widths = [Signed(63), Signed(32), gap, gap, Unsigned(bits as u8)];
        let square_gap = Unsigned(34);
        let row_widths = [
            Unsigned(65),
            remainder,
            remainder,
            Unsigned(33),
            square_gap,
            square_gap,
            Signed(32),
            remainder,
            remainder,
        ];
        w.slots = a
            .columns(s, cell_widths, |i, j| w.cell(p, x.unwrap(), j, i + 1))?
            .into_iter()
            .chain(a.columns(Shape::new(s.rows, 1)?, row_widths, |i, j| {
                w.rows.as_ref().unwrap()[j][i]
            })?)
            .collect();
        Ok(w)
    }
    pub(crate) fn values(&self) -> Option<&[i32]> {
        self.values.as_deref()
    }
    pub(crate) fn cell(
        &self,
        p: NormalizationParameters<'_>,
        x: &[i32],
        i: usize,
        j: usize,
    ) -> i128 {
        let q = i128::from(self.quotients.as_ref().unwrap()[i]);
        let s = self.rows.as_ref().unwrap()[i / self.shape.cols];
        let x = i128::from(x[i]);
        let remainder = || ((x - s[6]) << self.bits) - s[3] * q;
        match j {
            0 => x,
            1 => q,
            2 => i128::from(self.values.as_ref().unwrap()[i]),
            3 => remainder(),
            4 => s[3] - 1 - remainder(),
            _ => (q * i128::from(p.gain[i % self.shape.cols])) & ((1 << self.bits) - 1),
        }
    }
    pub(crate) fn reverse(
        &self,
        io: &mut Channel<'_, '_>,
        requests: &mut Requests,
        p: NormalizationParameters<'_>,
        x: Option<&[i32]>,
        out: &[Evaluation],
        carry: &[Evaluation],
    ) -> Result<Evaluation> {
        let s = self.shape;
        let n = s.len();
        let stride = s.stride();
        let count = out.len() + carry.len();
        if count == 0 || out.iter().chain(carry).any(|q| q.point.len() != s.vars()) {
            return Err("invalid normalization evaluation");
        }
        io.append(&(out.len() as u64));
        io.append(&(carry.len() as u64));
        for q in out.iter().chain(carry) {
            io.append_fields(&q.point);
            io.append_fields(&[q.value]);
        }
        let draw = io.draw(count + 9 + s.vars() + s.row_bits())?;
        let (a, rest) = draw.split_at(9);
        let (spot, rest) = rest.split_at(s.vars());
        let (row, mix) = rest.split_at(s.row_bits());
        let (mix_out, mix_in) = mix.split_at(out.len());
        let value = out
            .iter()
            .chain(carry)
            .zip(mix)
            .map(|(q, &a)| q.value * a)
            .sum();
        let real_width = F::from_u64(s.cols as u64);
        let one = F::one();
        let divisor = F::from_u64(1 << self.bits);
        let epsilon = F::from_i64(p.epsilon_variance_units);
        let relation = |v: &[F]| {
            let &[x, q, y, rem, gap, aff, var, vr, vg, root, err, rg, mean, mr, mg, gain, bias, lane, active, first, out, input, spot, row] =
                v
            else {
                unreachable!()
            };
            let centered = x - mean;
            let mean_check = if p.centered() {
                lane * x - first * (mean * real_width + mr)
            } else {
                lane * mean
            };
            let variance = lane * centered * centered - first * ((var - epsilon) * real_width + vr);
            let mut sums = a[0] * variance
                + a[2] * first * (var - root * root - err)
                + a[3] * first * (root + root - err - rg)
                + a[4] * mean_check;
            if !s.cols.is_power_of_two() {
                sums += a[1] * first * (vr + vg - real_width + one);
                if p.centered() {
                    sums += a[5] * first * (mr + mg - real_width + one);
                }
            }
            let quot = a[6] * (divisor * centered - root * q - rem)
                + a[7] * (root - one - rem - gap)
                + a[8] * (q * gain - divisor * (y - bias) - aff);
            row * sums + active * (out * y + spot * quot) + input * x
        };
        let mut row_weights = basis(row);
        row_weights[s.rows..].fill(F::zero());
        let degree = if n == s.cells() { 3 } else { 4 };
        let indices: Vec<_> = (0..15).collect();
        let (end, mut terminal) = io.fold(
            statement(value, s.vars(), degree),
            &indices,
            || {
                let x = x.unwrap();
                let mut cols: Vec<_> = (0..6)
                    .map(|j| {
                        Column::read(n, move |i| {
                            s.index(i)
                                .map_or(F::zero(), |i| F::from_i128(self.cell(p, x, i, j)))
                        })
                    })
                    .collect();
                cols.extend((0..9).map(|j| {
                    let mut values: Vec<_> = self
                        .rows
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|r| F::from_i128(r[j]))
                        .collect();
                    values.resize(s.rows(), F::zero());
                    Column::repeat(n, stride, values)
                }));
                let public = |v: &[i32]| {
                    let mut v: Vec<_> = v.iter().map(|&x| F::from_i32(x)).collect();
                    v.resize(stride, F::zero());
                    Column::repeat(n, 1, v)
                };
                let mask = |h| {
                    if s.cols == stride && h == s.rows() {
                        Column::repeat(n, n, vec![one])
                    } else {
                        Column::read(n, move |i| {
                            F::from_bool(i / stride < h && i % stride < s.cols)
                        })
                    }
                };
                let (r, c) = s.point(spot);
                cols.extend([
                    public(p.gain),
                    public(p.bias),
                    mask(s.rows()),
                    mask(s.rows),
                    Column::repeat(n, 1, (0..stride).map(|i| F::from_bool(i == 0)).collect()),
                    claim_weight(s, out, mix_out),
                    claim_weight(s, carry, mix_in),
                    Column::Tensor(basis(r), basis(c)),
                    Column::repeat(n, stride, row_weights.clone()),
                ]);
                cols
            },
            relation,
        )?;
        let (r, c) = s.point(&end.challenges);
        let row = basis(r);
        let col = basis(c);
        let mix_eval = |qs: &[Evaluation], coeff: &[F]| {
            qs.iter()
                .zip(coeff)
                .map(|(q, &m)| m * same_point(&q.point, &end.challenges))
                .sum()
        };
        let lanes: F = col[..s.cols].iter().copied().sum();
        let above: F = row[..s.rows].iter().copied().sum();
        terminal.extend([
            affine_sum(&col, p.gain),
            affine_sum(&col, p.bias),
            lanes,
            lanes * above,
            col[0],
            mix_eval(out, mix_out),
            mix_eval(carry, mix_in),
            same_point(spot, &end.challenges),
            inner(&row, &row_weights),
        ]);
        if end.output_claim != relation(&terminal) {
            return Err("invalid terminal normalization");
        }
        for (i, (&slot, &v)) in self.slots.iter().zip(&terminal[1..15]).enumerate() {
            ask(requests, slot, if i < 5 { &end.challenges } else { r }, v);
        }
        Ok(Evaluation {
            point: end.challenges,
            value: terminal[0],
        })
    }
}

pub(crate) fn claim_weight(s: Shape, qs: &[Evaluation], mix: &[F]) -> Column<'static> {
    let n = s.len();
    let Some(q) = qs.first() else {
        return Column::repeat(n, n, vec![F::zero()]);
    };
    let (_, c) = s.point(&q.point);
    if qs.iter().all(|q| s.point(&q.point).1 == c) {
        let mut row = vec![F::zero(); s.rows()];
        for (q, &m) in qs.iter().zip(mix) {
            merge(&mut row, &scaled_basis(s.point(&q.point).0, m));
        }
        return Column::Tensor(row, basis(c));
    }
    let terms: Vec<_> = qs
        .iter()
        .zip(mix)
        .map(|(q, &a)| {
            let (r, c) = s.point(&q.point);
            (scaled_basis(r, a), basis(c))
        })
        .collect();
    let mut values = vec![F::zero(); n];
    values
        .par_chunks_mut(s.stride())
        .with_min_len(8)
        .enumerate()
        .for_each(|(r, row)| {
            for (a, b) in &terms {
                row.iter_mut().zip(b).for_each(|(v, &w)| *v += a[r] * w);
            }
        });
    Column::repeat(n, 1, values)
}
