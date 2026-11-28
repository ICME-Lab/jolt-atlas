use crate::*;

#[derive(Clone, Copy)]
pub(crate) enum Table<'a> {
    Activation(&'a [i32]),
    Soft(SoftmaxTables<'a>, u128),
}

impl Table<'_> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Activation(a) => a.len(),
            Self::Soft(t, _) => t.sums.len(),
        }
    }
    pub(crate) fn same(self, b: Self) -> bool {
        match (self, b) {
            (Self::Activation(a), Self::Activation(b)) => a == b,
            (Self::Soft(a, r), Self::Soft(b, s)) => {
                r == s
                    && a.limit == b.limit
                    && a.probabilities == b.probabilities
                    && a.sums == b.sums
            }
            _ => false,
        }
    }
    pub(crate) fn get(self, i: usize) -> [F; 2] {
        match self {
            Self::Activation(a) => [F::from_i32(a[i]), F::zero()],
            Self::Soft(t, base) => {
                let previous = i.checked_sub(1).map_or(t.limit + 1, |j| t.sums[j]);
                let second = i128::from(t.sums[i]) - i128::from(t.sums[0])
                    + (i128::from(previous) - i128::from(t.limit) - 1) * base as i128;
                [
                    F::from_i64(i64::from(t.probabilities[i]) - i64::from(t.probabilities[0])),
                    F::from_i128(second),
                ]
            }
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Digit {
    pub(crate) id: Slot,
    pub(crate) shift: usize,
    pub(crate) bits: usize,
}
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Lookup {
    pub(crate) packed: Packed,
    pub(crate) digits: Vec<Digit>,
    pub(crate) vars: usize,
}

impl Lookup {
    pub(crate) fn record(
        a: &mut Advice,
        s: Shape,
        size: usize,
        code: impl Fn(usize) -> u32 + Sync,
    ) -> Result<Self> {
        if size < 2 || !size.is_power_of_two() {
            return Err("invalid lookup size");
        }
        let bits = size.ilog2() as usize;
        let chunk = if (17..=24).contains(&bits) { 3 } else { 4 };
        let shape = Shape::new(s.rows(), s.stride())?;
        let packed = a.pack(shape, bits, |i| i128::from(code(i)))?;
        let digits = (0..bits)
            .step_by(chunk)
            .map(|shift| {
                let bits = (bits - shift).min(chunk);
                Digit {
                    id: a.digit(shape, packed, shift, bits),
                    shift,
                    bits,
                }
            })
            .collect();
        Ok(Self {
            packed,
            digits,
            vars: shape.vars(),
        })
    }
    pub(crate) fn code(&self, a: &Advice, i: usize) -> usize {
        a.get(self.packed, i) as usize
    }
}

pub(crate) struct TableRead<'a> {
    pub(crate) table: Table<'a>,
    pub(crate) key: Lookup,
    pub(crate) point: Vec<F>,
    pub(crate) values: [F; 3],
}
pub(crate) type Reads<'a> = Vec<TableRead<'a>>;

pub(crate) fn finish_reads(
    io: &mut Channel<'_, '_>,
    reads: Reads<'_>,
    requests: &mut Requests,
) -> Result<()> {
    let mut batches: Vec<Reads<'_>> = Vec::new();
    for r in reads {
        let slot = batches
            .iter_mut()
            .find(|b| b[0].key.vars == r.key.vars && b[0].table.same(r.table));
        if let Some(b) = slot {
            b.push(r);
        } else {
            batches.push(vec![r]);
        }
    }
    batches
        .iter()
        .try_for_each(|b| lookup_batch(io, b, requests))
}

pub(crate) fn lookup_batch(
    io: &mut Channel<'_, '_>,
    batch: &[TableRead<'_>],
    requests: &mut Requests,
) -> Result<()> {
    let first = &batch[0];
    let len = first.table.len();
    let bits = len.ilog2() as usize;
    let n = 1 << first.key.vars;
    let step = ((64 << 20) / (n * first.key.digits.len() * 4)).clamp(1, 16);
    let draw = io.draw(batch.len() + 3)?;
    let (mix, coeff) = draw.split_at(3);
    let value = |i| {
        let [a, b] = first.table.get(i);
        mix[0] * F::from_u64(i as u64) + mix[1] * a + mix[2] * b
    };
    let start = batch
        .iter()
        .zip(coeff)
        .map(|(r, &c)| c * inner(&r.values, mix))
        .sum();
    let advice = io.advice();
    let (end, claims) = io.fold(
        statement(start, bits, 2),
        &[0],
        || {
            let span = batch.len().div_ceil(rayon::current_num_threads().min(4));
            let list = batch
                .par_chunks(span)
                .zip(coeff.par_chunks(span))
                .map(|(r, w)| {
                    let mut hist = vec![F::zero(); len];
                    for (read, &c) in r.iter().zip(w) {
                        for (i, m) in scaled_basis(&read.point, c).into_iter().enumerate() {
                            hist[read.key.code(advice.unwrap(), i)] += m;
                        }
                    }
                    hist
                })
                .reduce_with(|mut a, b| {
                    merge(&mut a, &b);
                    a
                })
                .unwrap();
            vec![Column::repeat(len, 1, list), Column::read(len, value)]
        },
        |v| v[0] * v[1],
    )?;
    let histogram = claims[0];
    let weights = basis(&end.challenges);
    let public: F = weights.iter().enumerate().map(|(i, &w)| w * value(i)).sum();
    if end.output_claim != histogram * public {
        return Err("invalid lookup table evaluation");
    }
    let parts = if batch.len() <= step {
        vec![histogram]
    } else {
        let parts = io.fields(batch.len().div_ceil(step), || {
            batch
                .par_chunks(step)
                .zip(coeff.par_chunks(step))
                .map(|(reads, mix)| {
                    reads
                        .iter()
                        .zip(mix)
                        .map(|(r, &m)| {
                            basis(&r.point)
                                .into_iter()
                                .enumerate()
                                .map(|(i, w)| w * weights[r.key.code(advice.unwrap(), i)])
                                .sum::<F>()
                                * m
                        })
                        .sum()
                })
                .collect()
        })?;
        if parts.iter().copied().sum::<F>() != histogram {
            return Err("invalid lookup batch total");
        }
        parts
    };
    let planes: Vec<_> = first
        .key
        .digits
        .iter()
        .map(|d| basis(&end.challenges[bits - d.shift - d.bits..bits - d.shift]))
        .collect();
    let jobs: Vec<_> = batch
        .chunks(step)
        .zip(coeff.chunks(step))
        .zip(parts)
        .collect();
    for pair in jobs.chunks(2) {
        for group in io.fork(b"atlas/lookup-links/v1", pair.len(), |i, io| {
            let ((reads, mix), sum) = pair[i];
            lookup_digits(io, reads, mix, &planes, sum)
        })? {
            requests.extend(group);
        }
    }
    Ok(())
}

pub(crate) fn lookup_digits(
    io: &mut Channel<'_, '_>,
    reads: &[TableRead<'_>],
    mix: &[F],
    planes: &[Vec<F>],
    sum: F,
) -> Result<Requests> {
    let vars = reads[0].key.vars;
    let n = 1 << vars;
    let degree = planes.len() + 1;
    let indices: Vec<_> = (0..reads.len() * degree)
        .filter(|i| i % degree != degree - 1)
        .collect();
    let advice = io.advice();
    let evaluate = |v: &[F]| {
        v.chunks_exact(degree)
            .zip(mix)
            .map(|(v, &m)| m * v.iter().copied().product::<F>())
            .sum()
    };
    let (end, outputs) = io.fold(
        statement(sum, vars, degree),
        &indices,
        || {
            let mut columns = Vec::new();
            for read in reads {
                let codes: Arc<[u32]> = (0..n)
                    .map(|i| read.key.code(advice.unwrap(), i) as u32)
                    .collect::<Vec<_>>()
                    .into();
                for (d, table) in read.key.digits.iter().zip(planes) {
                    let codes = Arc::clone(&codes);
                    let (shift, mask) = (d.shift, (1 << d.bits) - 1);
                    columns.push(Column::digit(n, table, move |i| {
                        (codes[i] as usize >> shift) & mask
                    }));
                }
                columns.push(Column::eq(&read.point));
            }
            columns
        },
        evaluate,
    )?;
    let mut terminal = Vec::new();
    let mut requests = Vec::new();
    for (r, q) in reads.iter().zip(outputs.chunks_exact(planes.len())) {
        terminal.extend_from_slice(q);
        terminal.push(same_point(&r.point, &end.challenges));
        for ((d, w), &v) in r.key.digits.iter().zip(planes).zip(q) {
            let id = d.id;
            requests.push(Request {
                id,
                evaluation: at(&end.challenges, v),
                weights: Some(w.clone()),
            });
            requests.push(Request {
                id,
                evaluation: at(&end.challenges, F::one()),
                weights: Some(vec![F::one(); 1 << d.bits]),
            });
        }
    }
    if end.output_claim != evaluate(&terminal) {
        return Err("invalid terminal lookup linkage");
    }
    Ok(requests)
}
