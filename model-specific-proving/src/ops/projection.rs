use crate::*;

#[derive(Clone, Copy)]
pub struct Projection<'a> {
    pub weights: &'a [i32],
    pub bias: &'a [i32],
}

pub(crate) fn projection_shape(s: Shape, p: Projection<'_>) -> Result<Shape> {
    let output = Shape::new(s.rows, p.bias.len())?;
    if p.weights.len() != s.cols * output.cols {
        return Err("invalid projection weights");
    }
    Ok(output)
}

pub(crate) fn project(
    x: &[i32],
    s: Shape,
    bits: u32,
    p: Projection<'_>,
) -> Result<(Vec<i32>, Vec<u32>)> {
    let shape = projection_shape(s, p)?;
    if x.len() != s.cells() {
        return Err("invalid projection input");
    }
    if let Some(witness) = metal::project(x, s, bits, p) {
        return Ok(witness);
    }
    let n = shape.cols;
    let rows = p.weights.chunks_exact(s.cols);
    let bound: Vec<u128> = rows
        .clone()
        .map(|w| w.iter().map(|x| u128::from(x.unsigned_abs())).sum())
        .collect();
    let mut result = vec![0; shape.cells()];
    let mut rem = vec![0; result.len()];
    result
        .par_chunks_mut(2 * n)
        .zip(rem.par_chunks_mut(2 * n))
        .zip(x.par_chunks(2 * s.cols))
        .try_for_each(|((value, rem), x)| -> Result<()> {
            let (a, b) = x.split_at(s.cols);
            let (ma, mb) = (magnitude(a), magnitude(b));
            let limit = i64::MAX as u128;
            let mut write = |i, y: i128, bias: i32| -> Result<()> {
                let raw = y + (i128::from(bias) << bits);
                value[i] = i32::try_from(raw >> bits).map_err(|_| "projection exceeds i32")?;
                rem[i] = (raw & ((1 << bits) - 1)) as u32;
                Ok(())
            };
            for (i, ((w, &bnd), &bias)) in rows.clone().zip(&bound).zip(p.bias).enumerate() {
                let narrow = ma * bnd <= limit;
                let second = mb * bnd <= limit;
                if !b.is_empty() && narrow && second {
                    let [x, y] = dot_two(a, b, w);
                    write(i, x, bias)?;
                    write(n + i, y, bias)?;
                } else {
                    write(i, dot_i32(a, w, narrow), bias)?;
                    if !b.is_empty() {
                        write(n + i, dot_i32(b, w, second), bias)?;
                    }
                }
            }
            Ok(())
        })?;
    Ok((result, rem))
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Rounded {
    pub(crate) shape: Shape,
    #[serde(with = "trace_array")]
    pub(crate) output: Option<Vec<i32>>,
    pub(crate) range: Option<Slot>,
    pub(crate) rem: Slot,
    pub(crate) bits: u32,
}

impl Rounded {
    pub(crate) fn rounded(
        shape: Shape,
        bits: u32,
        f: impl Fn(usize, usize) -> i128 + Sync,
    ) -> Result<(Vec<i32>, Vec<u32>)> {
        let values = (0..shape.cells())
            .into_par_iter()
            .with_min_len(512)
            .map(|i| {
                let raw = f(i / shape.cols, i % shape.cols);
                let integer = i32::try_from(raw >> bits).map_err(|_| "fixed-point overflow")?;
                Ok((integer, (raw & ((1 << bits) - 1)) as u32))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(values.into_iter().unzip())
    }
    pub(crate) fn record(
        a: &mut Advice,
        shape: Shape,
        bits: u32,
        check: bool,
        values: Option<(Vec<i32>, Vec<u32>)>,
    ) -> Result<Self> {
        let (output, rem) = values.unzip();
        let range = check
            .then(|| {
                a.column(shape, Width::Signed(32), |i| {
                    i128::from(output.as_ref().unwrap()[i])
                })
            })
            .transpose()?;
        let rem = a.column(shape, Width::Unsigned(bits as u8), |i| {
            i128::from(rem.as_ref().unwrap()[i])
        })?;
        Ok(Self {
            shape,
            output,
            range,
            rem,
            bits,
        })
    }
    pub(crate) fn apply(
        a: &mut Advice,
        s: Shape,
        bits: u32,
        p: Projection<'_>,
        x: Option<&[i32]>,
        check: bool,
    ) -> Result<Self> {
        let shape = projection_shape(s, p)?;
        let witness = x.map(|x| project(x, s, bits, p)).transpose()?;
        Self::record(a, shape, bits, check, witness)
    }
    pub(crate) fn values(&self) -> Option<&[i32]> {
        self.output.as_deref()
    }
    pub(crate) fn remainder(
        &self,
        io: &mut Channel<'_, '_>,
        r: &mut Requests,
        claim: &Evaluation,
    ) -> Result<F> {
        let advice = io.advice();
        let [v] = io.values(|| {
            [self.shape.eval_by(&claim.point, |i, j| {
                advice.unwrap().read(self.rem, i * self.shape.stride() + j) as i128
            })]
        })?;
        if let Some(slot) = self.range {
            ask(r, slot, &claim.point, claim.value);
        }
        ask(r, self.rem, &claim.point, v);
        Ok(v)
    }
    pub(crate) fn raw(
        &self,
        io: &mut Channel<'_, '_>,
        r: &mut Requests,
        q: &Evaluation,
    ) -> Result<F> {
        Ok(q.value * F::from_u64(1 << self.bits) + self.remainder(io, r, q)?)
    }
}

pub(crate) type ProjectionClaim<'a> = (&'a Rounded, Projection<'a>, Evaluation);

pub(crate) fn projections(
    io: &mut Channel<'_, '_>,
    requests: &mut Requests,
    s: Shape,
    bits: u32,
    claims: &[ProjectionClaim<'_>],
    input: Option<&[i32]>,
) -> Result<Vec<Evaluation>> {
    if claims.is_empty() {
        return Err("empty projection batch");
    }
    let rem = claims
        .iter()
        .map(|(w, _, q)| w.remainder(io, requests, q))
        .collect::<Result<Vec<_>>>()?;
    io.append(&(claims.len() as u64));
    for ((_, p, q), &r) in claims.iter().zip(&rem) {
        if q.point.len() != projection_shape(s, *p)?.vars() {
            return Err("wrong projection point");
        }
        io.append_fields(&q.point);
        io.append_fields(&[q.value, r]);
    }
    let mix = io.draw(claims.len())?;
    let scale = F::from_u64(1 << bits);
    let width = s.stride();
    let mut groups = Vec::<(&[F], Vec<F>)>::new();
    let mut saved = Vec::<(&[i32], &[F], Vec<F>)>::new();
    let mut sum = F::zero();
    for (i, (((_, p, q), r), m)) in claims.iter().zip(rem).zip(mix).enumerate() {
        let (rows, cols) = q.point.split_at(s.row_bits());
        let c = basis(cols);
        let bias = affine_sum(&c, p.bias);
        sum += m * (scale * (q.value - prefix(rows, s.rows) * bias) + r);
        let j = groups
            .iter()
            .position(|(r, _)| *r == rows)
            .unwrap_or_else(|| {
                groups.push((rows, vec![F::zero(); width]));
                groups.len() - 1
            });
        let dest = &mut groups[j].1;
        let same = |w, c: &[F]| std::ptr::eq(p.weights, w) && cols == c;
        if let Some((_, _, v)) = saved.iter().find(|(w, c, _)| same(*w, c)) {
            for (x, &v) in dest.iter_mut().zip(v) {
                *x += m * v;
            }
        } else if claims[i + 1..]
            .iter()
            .any(|(_, p, q)| same(p.weights, &q.point[s.row_bits()..]))
        {
            let mut v = vec![F::zero(); width];
            project_rows(&mut v, p.weights, s.cols, &c);
            for (x, &v) in dest.iter_mut().zip(&v) {
                *x += m * v;
            }
            saved.push((p.weights, cols, v));
        } else {
            let c: Vec<_> = c.into_iter().map(|v| m * v).collect();
            project_rows(dest, p.weights, s.cols, &c);
        }
    }
    let rounds = width.ilog2() as usize;
    let (end, values) = io.sumcheck(
        statement(sum, rounds, 2),
        groups.len(),
        || {
            let pairs = groups
                .iter()
                .map(|(r, c)| {
                    let mut x = vec![F::zero(); width];
                    project_rows(&mut x, input.unwrap(), s.cols, &basis(r));
                    (x, c.clone())
                })
                .collect();
            Products(pairs, rounds)
        },
        |w| w.0.iter().map(|(a, _)| a[0]).collect(),
    )?;
    let weight = basis(&end.challenges);
    let check: F = groups
        .iter()
        .zip(&values)
        .map(|((_, c), &v)| v * inner(c, &weight))
        .sum();
    if check != end.output_claim {
        return Err("invalid terminal projection");
    }
    Ok(groups
        .into_iter()
        .zip(values)
        .map(|((r, _), value)| Evaluation {
            point: [r, &end.challenges].concat(),
            value,
        })
        .collect())
}

#[derive(Clone, Copy)]
pub struct Input {
    pub rows: usize,
    pub width: usize,
    pub bits: u32,
}

impl Input {
    pub fn execute(self, x: &[i32], p: Projection<'_>) -> crate::Result<(Vec<i32>, Vec<u32>)> {
        if self.bits > 30 {
            return Err("invalid projection precision");
        }
        project(x, Shape::new(self.rows, self.width)?, self.bits, p)
    }
}

pub(crate) fn magnitude(x: &[i32]) -> u128 {
    u128::from(x.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0))
}

pub(crate) fn dot_i32(a: &[i32], b: &[i32], narrow: bool) -> i128 {
    if !narrow {
        return a
            .iter()
            .zip(b)
            .map(|(&x, &y)| i128::from(x) * i128::from(y))
            .sum();
    }
    let a = a.as_chunks::<4>();
    let b = b.as_chunks::<4>();
    let mut sum = [0i64; 4];
    for (x, y) in a.0.iter().zip(b.0) {
        for i in 0..4 {
            sum[i] += i64::from(x[i]) * i64::from(y[i]);
        }
    }
    let tail: i64 =
        a.1.iter()
            .zip(b.1)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum();
    i128::from(sum.into_iter().sum::<i64>() + tail)
}

pub(crate) fn dot_two(a: &[i32], b: &[i32], weight: &[i32]) -> [i128; 2] {
    let [a, b, w] = [a, b, weight].map(|v| v.as_chunks::<4>());
    let mut sums = [[0i64; 4]; 2];
    for ((x, y), z) in a.0.iter().zip(b.0).zip(w.0) {
        for i in 0..4 {
            let z = i64::from(z[i]);
            sums[0][i] += i64::from(x[i]) * z;
            sums[1][i] += i64::from(y[i]) * z;
        }
    }
    std::array::from_fn(|i| {
        let tail: i64 = [a.1, b.1][i]
            .iter()
            .zip(w.1)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum();
        i128::from(sums[i].into_iter().sum::<i64>() + tail)
    })
}
