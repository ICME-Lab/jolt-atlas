use crate::*;

#[derive(Copy, Clone)]
pub struct Rotary<'a> {
    pub cos: &'a [i32],
    pub sin: &'a [i32],
}

impl Rotary<'_> {
    pub(crate) fn record(
        self,
        a: &mut Advice,
        s: Shape,
        bits: u32,
        x: Option<&[i32]>,
    ) -> Result<Rounded> {
        let half = s.cols / 2;
        if half == 0
            || !s.cols.is_power_of_two()
            || self.cos.len() != s.rows * half
            || self.sin.len() != self.cos.len()
        {
            return Err("invalid RoPE table");
        }
        let witness = x
            .map(|x| {
                Rounded::rounded(s, bits, |r, c| {
                    let i = r * half + c % half;
                    let sign = if c < half { -1 } else { 1 };
                    let a = i128::from(self.cos[i]) * i128::from(x[r * s.cols + c]);
                    let b = i128::from(self.sin[i]) * i128::from(x[r * s.cols + (c ^ half)]);
                    a + sign * b
                })
            })
            .transpose()?;
        Rounded::record(a, s, bits, true, witness)
    }
    pub(crate) fn reverse(
        self,
        io: &mut Channel<'_, '_>,
        r: &mut Requests,
        w: &Rounded,
        input: Option<&[i32]>,
        claims: &[Evaluation],
    ) -> Result<Evaluation> {
        let s = w.shape;
        let half = s.cols / 2;
        let mut weights = vec![F::zero(); s.len()];
        let mut sum = F::zero();
        for (q, m) in claims.iter().zip(io.draw(claims.len())?) {
            sum += m * w.raw(io, r, q)?;
            merge(&mut weights, &scaled_basis(&q.point, m));
        }
        for (r, row) in weights.chunks_exact_mut(s.cols).take(s.rows).enumerate() {
            let (left, right) = row.split_at_mut(half);
            for (i, (x, y)) in left.iter_mut().zip(right).enumerate() {
                let c = F::from_i32(self.cos[r * half + i]);
                let t = F::from_i32(self.sin[r * half + i]);
                (*x, *y) = (*x * c + *y * t, *y * c - *x * t);
            }
        }
        io.dot(sum, weights, || {
            (0..s.len()).map(|i| s.value(input.unwrap(), i)).collect()
        })
    }
}

pub struct Attention<'a> {
    pub queries: Vec<Projection<'a>>,
    pub groups: Vec<[Projection<'a>; 2]>,
    pub output: Projection<'a>,
    pub rotary: Option<Rotary<'a>>,
    pub mask: SoftmaxMask,
    pub tables: SoftmaxTables<'a>,
    pub factor: i32,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct HeadInput {
    pub(crate) projection: Rounded,
    pub(crate) norm: Option<Normalized>,
    pub(crate) rotary: Option<Rounded>,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Head {
    pub(crate) softmax: SoftTrace,
    pub(crate) product: Rounded,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct AttentionTrace {
    pub(crate) queries: Vec<HeadInput>,
    pub(crate) keys: Vec<HeadInput>,
    pub(crate) values: Vec<Rounded>,
    pub(crate) heads: Vec<Head>,
    pub(crate) output: Rounded,
}

pub(crate) fn join_heads(shape: Shape, heads: &[Head], channels: usize) -> Option<Vec<i32>> {
    heads.first()?.product.values()?;
    let mut joined = Vec::with_capacity(shape.cells());
    for row in 0..shape.rows {
        for head in heads {
            joined.extend_from_slice(&head.product.values().unwrap()[row * channels..][..channels]);
        }
    }
    Some(joined)
}

impl HeadInput {
    pub(crate) fn normal(&self) -> Option<&[i32]> {
        self.norm
            .as_ref()
            .map_or(self.projection.values(), Normalized::values)
    }
    pub(crate) fn values(&self) -> Option<&[i32]> {
        self.rotary
            .as_ref()
            .map_or_else(|| self.normal(), Rounded::values)
    }
    pub(crate) fn reverse(
        &self,
        io: &mut Channel<'_, '_>,
        r: &mut Requests,
        p: &Attention<'_>,
        norm: Option<NormalizationParameters<'_>>,
        mut q: Vec<Evaluation>,
    ) -> Result<Vec<Evaluation>> {
        if let Some((op, w)) = p.rotary.zip(self.rotary.as_ref()) {
            q = vec![op.reverse(io, r, w, self.normal(), &q)?];
        }
        if let Some((op, w)) = norm.zip(self.norm.as_ref()) {
            q = vec![w.reverse(io, r, op, self.projection.values(), &q, &[])?];
        }
        Ok(q)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AttentionPlan<'a> {
    pub(crate) p: &'a Attention<'a>,
    pub(crate) shape: Shape,
    pub(crate) bits: u32,
    pub(crate) norm: Option<[NormalizationParameters<'a>; 2]>,
}

impl<'a> AttentionPlan<'a> {
    pub(crate) fn factors(self) -> (i32, u32) {
        let shift = self.p.factor.trailing_zeros().min(self.bits * 2);
        (self.p.factor >> shift, self.bits * 2 - shift)
    }
    pub(crate) fn norm(self, i: usize) -> Option<NormalizationParameters<'a>> {
        self.norm.map(|n| n[i])
    }
    pub(crate) fn scores_fit(self) -> bool {
        let scale = 1u128 << self.bits;
        let rotation = self.p.rotary.map(|r| {
            r.cos
                .iter()
                .zip(r.sin)
                .map(|(&a, &b)| {
                    ceil_sqrt(
                        u128::from(a.unsigned_abs()).pow(2) + u128::from(b.unsigned_abs()).pow(2),
                    )
                })
                .max()
                .unwrap_or(0)
        });
        let bound = |p: NormalizationParameters<'_>| {
            let q = p.narrowed(self.bits)?;
            let w = ceil_sqrt(p.gain.len() as u128);
            let gain = u128::from(p.gain.iter().map(|x| x.unsigned_abs()).max()?);
            let bias = u128::from(p.bias.iter().map(|x| x.unsigned_abs()).max()?);
            let n = (q * gain).div_ceil(scale) + w * (bias + 1);
            Some(rotation.map_or(n, |rot| (rot * n).div_ceil(scale) + w))
        };
        self.norm(0)
            .and_then(bound)
            .zip(self.norm(1).and_then(bound))
            .and_then(|(a, b)| a.checked_mul(b))
            .and_then(|p| p.checked_mul(self.p.factor as u128))
            .is_some_and(|x| x.div_ceil(scale * scale) <= i32::MAX as u128)
    }
    pub(crate) fn record(self, a: &mut Advice, x: Option<&[i32]>) -> Result<AttentionTrace> {
        let p = self.p;
        if p.groups.is_empty()
            || p.queries.is_empty()
            || p.queries.len() % p.groups.len() != 0
            || p.factor <= 0
        {
            return Err("invalid Attention dimensions");
        }
        let d = p.queries[0].bias.len();
        let channels = p.groups[0][1].bias.len();
        if !d.is_power_of_two()
            || !channels.is_power_of_two()
            || p.queries.iter().any(|p| p.bias.len() != d)
            || p.groups
                .iter()
                .any(|[k, v]| k.bias.len() != d || v.bias.len() != channels)
        {
            return Err("invalid Attention widths");
        }
        let specs = || {
            p.queries
                .iter()
                .copied()
                .chain(p.groups.iter().map(|g| g[0]))
                .chain(p.groups.iter().map(|g| g[1]))
        };
        let mut grouped = x
            .and_then(|x| metal::grouped(x, self.shape, self.bits, specs()))
            .unwrap_or_default()
            .into_iter();
        let mut apply = |a: &mut Advice, proj| {
            if let Some(witness) = grouped.next() {
                Rounded::record(
                    a,
                    projection_shape(self.shape, proj)?,
                    self.bits,
                    true,
                    Some(witness),
                )
            } else {
                Rounded::apply(a, self.shape, self.bits, proj, x, true)
            }
        };
        let mut head = |proj, norm: Option<NormalizationParameters<'a>>| {
            let projection = apply(a, proj)?;
            let y = projection.values();
            let norm = norm
                .map(|p| Normalized::record(a, projection.shape, self.bits, p, y))
                .transpose()?;
            let y = norm.as_ref().map_or(y, Normalized::values);
            let rotary = p
                .rotary
                .map(|op| op.record(a, projection.shape, self.bits, y))
                .transpose()?;
            Ok(HeadInput {
                projection,
                norm,
                rotary,
            })
        };
        let queries = p
            .queries
            .iter()
            .map(|&q| head(q, self.norm(0)))
            .collect::<Result<Vec<_>>>()?;
        let keys = p
            .groups
            .iter()
            .map(|[k, _]| head(*k, self.norm(1)))
            .collect::<Result<Vec<_>>>()?;
        let values = p
            .groups
            .iter()
            .map(|[_, v]| apply(a, *v))
            .collect::<Result<Vec<_>>>()?;
        let transpose: Vec<_> = values
            .iter()
            .map(|v| {
                v.values().map(|v| {
                    (0..channels)
                        .flat_map(|c| v[c..].iter().step_by(channels).copied())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let n = self.shape.rows;
        let (factor, bits) = self.factors();
        let soft = Softmax::new(n, p.mask, p.tables)?;
        let per = queries.len() / keys.len();
        let check = !self.scores_fit();
        let calc = |i: usize| -> Result<_> {
            let group = i / per;
            let (Some(q), Some(k), Some(v)) = (
                queries[i].values(),
                keys[group].values(),
                transpose[group].as_deref(),
            ) else {
                return Ok(None);
            };
            let narrow = magnitude(q) * magnitude(k) * d as u128 <= i64::MAX as u128;
            let score =
                |r, c| i128::from(factor) * dot_i32(&q[r * d..][..d], &k[c * d..][..d], narrow);
            let witness = soft.eval(bits, score)?;
            let narrow = magnitude(&witness.p) * magnitude(v) * n as u128 <= i64::MAX as u128;
            let product = Rounded::rounded(values[group].shape, self.bits, |r, c| {
                let len = soft.columns(r);
                dot_i32(&witness.p[r * n..][..len], &v[c * n..][..len], narrow)
            })?;
            Ok(Some((witness, product)))
        };
        let mut heads = Vec::with_capacity(queries.len());
        let mut save = |i: usize, w: Option<(_, _)>| -> Result<()> {
            let (w, product) = w.unzip();
            heads.push(Head {
                softmax: soft.record(a, bits, check, w)?,
                product: Rounded::record(a, values[i / per].shape, self.bits, true, product)?,
            });
            Ok(())
        };
        let batch = if x.is_some() && n * n * 20 + soft.shape.len() * 4 <= 32 << 20 {
            2
        } else {
            1
        };
        for i in (0..queries.len()).step_by(batch) {
            if batch == 2 && i + 1 < queries.len() {
                let (left, right) = rayon::join(|| calc(i), || calc(i + 1));
                save(i, left?)?;
                save(i + 1, right?)?;
            } else {
                save(i, calc(i)?)?;
            }
        }
        let shape = Shape::new(n, channels * heads.len())?;
        let joined = join_heads(shape, &heads, channels);
        let output = Rounded::apply(a, shape, self.bits, p.output, joined.as_deref(), true)?;
        Ok(AttentionTrace {
            queries,
            keys,
            values,
            heads,
            output,
        })
    }
    pub(crate) fn reverse(
        self,
        io: &mut Channel<'_, '_>,
        r: &mut Requests,
        reads: &mut Reads<'a>,
        w: &AttentionTrace,
        x: Option<&[i32]>,
        out: Evaluation,
    ) -> Result<Vec<Evaluation>> {
        let p = self.p;
        let c = w.values[0].shape.cols;
        let shape = Shape::new(self.shape.rows, c * w.heads.len())?;
        let per = w.heads.len() / w.keys.len();
        let soft = Softmax::new(shape.rows, p.mask, p.tables)?;
        let (factor, bits) = self.factors();
        let joined = join_heads(shape, &w.heads, c);
        let q = projections(
            io,
            r,
            shape,
            self.bits,
            &[(&w.output, p.output, out)],
            joined.as_deref(),
        )?
        .remove(0);
        drop(joined);
        let (row, col) = shape.point(&q.point);
        let (head, col) = col.split_at(col.len() - c.ilog2() as usize);
        let point = [row, col].concat();
        let head_weights = basis(head);
        let mut total = F::zero();
        let mut requests = Vec::new();
        for (group, (key, value)) in w.keys.iter().zip(&w.values).enumerate() {
            let weights = basis(col);
            let v = value.values().map(|x| {
                let mut v: Vec<_> = x.chunks_exact(c).map(|x| affine_sum(&weights, x)).collect();
                v.resize(shape.rows(), F::zero());
                v
            });
            let mut key_claims = Vec::new();
            for start in (group * per..(group + 1) * per).step_by(2) {
                let count = ((group + 1) * per - start).min(2);
                let y = io.fields(count, || {
                    w.heads[start..start + count]
                        .iter()
                        .map(|h| h.product.shape.eval(h.product.values().unwrap(), &point))
                        .collect()
                })?;
                let terms = io.fork(b"atlas/attention-heads/v1", count, |j, io| {
                    let i = start + j;
                    let h = &w.heads[i];
                    let q = &w.queries[i];
                    let mut local = Vec::new();
                    let mut lookup = Vec::new();
                    let sum = h.product.raw(io, &mut local, &at(&point, y[j]))?;
                    let (score, v) = soft.reverse(
                        io,
                        &mut local,
                        &mut lookup,
                        &h.softmax,
                        sum,
                        row,
                        v.as_deref(),
                        bits,
                    )?;
                    let [q_claim, k_claim] = qk(
                        io,
                        &soft,
                        q.projection.shape,
                        factor,
                        score,
                        q.values().zip(key.values()),
                    )?;
                    let q_claims = q.reverse(io, &mut local, p, self.norm(0), vec![q_claim])?;
                    let v = Evaluation {
                        point: [v.point.as_slice(), col].concat(),
                        value: v.value,
                    };
                    Ok((q_claims, k_claim, v, local, lookup))
                })?;
                for (j, (query, key, v, local, lookup)) in terms.into_iter().enumerate() {
                    let i = start + j;
                    total += head_weights[i] * y[j];
                    r.extend(local);
                    reads.extend(lookup);
                    requests.extend(
                        query
                            .into_iter()
                            .map(|q| (&w.queries[i].projection, p.queries[i], q)),
                    );
                    key_claims.push(key);
                    requests.push((value, p.groups[group][1], v));
                }
            }
            let k = key.reverse(io, r, p, self.norm(1), key_claims)?;
            requests.extend(
                k.into_iter()
                    .map(|q| (&key.projection, p.groups[group][0], q)),
            );
        }
        if total != q.value {
            return Err("invalid Attention concatenation");
        }
        projections(io, r, self.shape, self.bits, &requests, x)
    }
}

pub(crate) fn qk(
    io: &mut Channel<'_, '_>,
    soft: &Softmax<'_>,
    s: Shape,
    factor: i32,
    q: Evaluation,
    input: Option<(&[i32], &[i32])>,
) -> Result<[Evaluation; 2]> {
    let (row, col) = s.point(&q.point);
    let a = basis(row);
    let b = basis(col);
    let f = F::from_i32(factor);
    let n = s.len();
    let d = s.cols;
    let (end, v) = io.fold(
        statement(q.value, s.vars(), 3),
        &[0, 1],
        || {
            let (query, key) = input.unwrap();
            let mut prefixes = vec![F::zero(); n];
            let mut sum = vec![F::zero(); d];
            let mut last = 0;
            for i in 0..s.rows {
                let width = soft.columns(i);
                for j in last..width {
                    for (out, &x) in sum.iter_mut().zip(&key[j * d..][..d]) {
                        *out += b[j] * F::from_i32(x);
                    }
                }
                last = width;
                prefixes[i * d..][..d].copy_from_slice(&sum);
            }
            vec![
                Column::read(n, move |i| s.value(query, i)),
                Column::repeat(n, 1, prefixes),
                Column::repeat(n, d, a),
            ]
        },
        |v| f * v[0] * v[1] * v[2],
    )?;
    let (r, c) = s.point(&end.challenges);
    if end.output_claim != f * v[0] * v[1] * same_point(row, r) {
        return Err("invalid terminal QK");
    }
    let mut row = basis(r);
    row[s.rows..].fill(F::zero());
    if soft.mask == SoftmaxMask::Causal {
        for i in (0..s.rows - 1).rev() {
            let x = row[i + 1];
            row[i] += x;
        }
    } else {
        let sum = row.iter().copied().sum();
        row[..s.rows].fill(sum);
    }
    for (r, w) in row.iter_mut().zip(b) {
        *r *= w;
    }
    let c_weights = basis(c);
    let k = io.dot(v[1], row, || {
        let key = input.unwrap().1;
        let mut out: Vec<_> = key
            .chunks_exact(d)
            .map(|x| affine_sum(&c_weights, x))
            .collect();
        out.resize(s.rows(), F::zero());
        out
    })?;
    let k = Evaluation {
        point: [k.point.as_slice(), c].concat(),
        value: k.value,
    };
    Ok([
        Evaluation {
            point: end.challenges,
            value: v[0],
        },
        k,
    ])
}
