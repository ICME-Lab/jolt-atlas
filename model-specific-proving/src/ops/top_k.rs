use crate::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    pub id: usize,
    pub logit: i32,
}
#[derive(Clone)]
pub struct TopKConfig {
    pub positions: Range<usize>,
    pub k: usize,
    pub rows_per_block: usize,
    pub vocab_per_block: usize,
}

pub(crate) struct Top<'a> {
    pub(crate) cfg: &'a TopKConfig,
    pub(crate) input: Shape,
    pub(crate) weights: &'a [i32],
    pub(crate) bits: u32,
}
pub(crate) struct TopBounds {
    pub(crate) row: usize,
    pub(crate) col: usize,
    pub(crate) shape: Shape,
    pub(crate) gaps: [Slot; 2],
}

pub(crate) fn rank(x: &Candidate) -> (i64, usize) {
    (-i64::from(x.logit), x.id)
}

pub(crate) fn aligned(mut range: Range<usize>, max: usize) -> impl Iterator<Item = (usize, usize)> {
    std::iter::from_fn(move || {
        if range.is_empty() {
            return None;
        }
        let first = range.start;
        let mut size = (1 << range.len().ilog2()).min(max);
        if first != 0 {
            size = size.min(1 << first.trailing_zeros());
        }
        range.start += size;
        Some((first, size))
    })
}

impl<'a> Top<'a> {
    pub(crate) fn new(
        cfg: &'a TopKConfig,
        input: Shape,
        weights: &'a [i32],
        bits: u32,
    ) -> Result<Self> {
        if cfg.positions.is_empty()
            || cfg.positions.end > input.rows
            || !(1..=weights.len() / input.cols).contains(&cfg.k)
            || !cfg.rows_per_block.is_power_of_two()
            || !cfg.vocab_per_block.is_power_of_two()
        {
            return Err("invalid Top-K configuration");
        }
        Ok(Self {
            cfg,
            input,
            weights,
            bits,
        })
    }
    pub(crate) fn select(&self, x: &[i32]) -> Result<(Vec<Vec<Candidate>>, Vec<i128>)> {
        let mut candidates = Vec::new();
        let mut raw = Vec::new();
        let cols = self.input.cols;
        for r in self.cfg.positions.clone() {
            let row = &x[r * cols..][..cols];
            let sums: Vec<_> = self
                .weights
                .par_chunks_exact(cols)
                .with_min_len(128)
                .map(|w| dot_i32(w, row, false))
                .collect();
            let mut top = sums
                .iter()
                .enumerate()
                .map(|(id, &v)| {
                    Ok(Candidate {
                        id,
                        logit: i32::try_from(v >> self.bits).map_err(|_| "logit exceeds i32")?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if self.cfg.k < top.len() {
                top.select_nth_unstable_by_key(self.cfg.k, rank);
                top.truncate(self.cfg.k);
            }
            top.sort_unstable_by_key(rank);
            candidates.push(top);
            raw.extend(sums);
        }
        Ok((candidates, raw))
    }
    pub(crate) fn limits(&self, row: &[Candidate], i: usize) -> [i128; 2] {
        let scale = 1i128 << self.bits;
        if let Some(c) = row.iter().find(|c| c.id == i) {
            let x = scale * i128::from(c.logit);
            return [x, x + scale - 1];
        }
        let c = row.last().unwrap();
        [
            scale * i128::from(i32::MIN),
            scale * (i128::from(c.logit) + i128::from(i > c.id)) - 1,
        ]
    }
    pub(crate) fn evaluate(&self, row: &[Candidate], first: usize, c: &[F]) -> [F; 2] {
        let scale = 1i128 << self.bits;
        let last = row.last().unwrap();
        let lo = scale * i128::from(i32::MIN);
        let hi = scale * i128::from(last.logit) - 1;
        let suffix: F = c
            .iter()
            .skip((last.id + 1).saturating_sub(first))
            .copied()
            .sum();
        let mut result = [F::from_i128(lo), F::from_i128(hi) + suffix.times(scale)];
        for cand in row {
            if let Some(&w) = cand.id.checked_sub(first).and_then(|i| c.get(i)) {
                let x = scale * i128::from(cand.logit);
                result[0] += w.times(x - lo);
                result[1] += w.times(x + scale - 1 - hi - scale * i128::from(cand.id > last.id));
            }
        }
        result
    }
    pub(crate) fn record(
        &self,
        a: &mut Advice,
        top: &[Vec<Candidate>],
        raw: Option<&[i128]>,
    ) -> Result<Vec<TopBounds>> {
        let vocab = self.weights.len() / self.input.cols;
        if top.len() != self.cfg.positions.len()
            || top.iter().any(|row| {
                row.len() != self.cfg.k
                    || row.windows(2).any(|v| rank(&v[0]) >= rank(&v[1]))
                    || row
                        .iter()
                        .enumerate()
                        .any(|(i, c)| c.id >= vocab || row[..i].iter().any(|x| x.id == c.id))
            })
        {
            return Err("invalid Top-K candidates");
        }
        let mut shapes = Vec::new();
        let max = self.cfg.vocab_per_block.min(1 << 17);
        for (row, n) in aligned(self.cfg.positions.clone(), self.cfg.rows_per_block) {
            for (col, m) in aligned(0..vocab, max) {
                let shape = Shape::new(n, m)?;
                let gap = |i: usize| {
                    let r = row + i / m - self.cfg.positions.start;
                    let c = col + i % m;
                    let [lo, hi] = self.limits(top[r].as_slice(), c);
                    let x = raw.unwrap()[r * vocab + c];
                    [x - lo, hi - x]
                };
                let w = Width::Unsigned(self.bits as u8 + 32);
                let gaps = a.columns(shape, [w; 2], |side, i| gap(i)[side])?;
                shapes.push(TopBounds {
                    row,
                    col,
                    shape,
                    gaps,
                });
            }
        }
        Ok(shapes)
    }
    pub(crate) fn reverse(
        &self,
        io: &mut Channel<'_, '_>,
        r: &mut Requests,
        rects: &[TopBounds],
        top: &[Vec<Candidate>],
        values: Option<&[i32]>,
    ) -> Result<Vec<Evaluation>> {
        let mut claims = Vec::new();
        let cols = self.input.cols;
        let project = |x: &[i32], coeff: &[F]| {
            let mut t = vec![F::zero(); self.input.stride()];
            project_rows(&mut t, x, cols, coeff);
            t
        };
        let draw = |io: &mut Channel<'_, '_>, n| if n == 0 { Ok(Vec::new()) } else { io.draw(n) };
        for group in rects.chunk_by(|x, y| x.row == y.row) {
            let start = group[0].row;
            let vars = group[0].shape.row_bits();
            let row = draw(io, vars)?;
            let r_weight = basis(&row);
            let witness = values.map(|x| project(&x[start * cols..], &r_weight));
            let mut terms = Vec::with_capacity(group.len());
            for b in group {
                let c = draw(io, b.shape.vars() - vars)?;
                let point = [row.as_slice(), &c].concat();
                let weight = basis(&c);
                let matrix = project(&self.weights[b.col * cols..], &weight);
                let mut bounds = [F::zero(); 2];
                for (i, &x) in r_weight.iter().enumerate() {
                    let y = &top[b.row + i - self.cfg.positions.start];
                    for (b, v) in bounds.iter_mut().zip(self.evaluate(y, b.col, &weight)) {
                        *b += x * v;
                    }
                }
                let [value] = io.values(|| [inner(witness.as_ref().unwrap(), &matrix)])?;
                ask(r, b.gaps[0], &point, value - bounds[0]);
                ask(r, b.gaps[1], &point, bounds[1] - value);
                terms.push((value, matrix));
            }
            let mut weight = vec![F::zero(); self.input.stride()];
            let mut sum = F::zero();
            for ((v, c), a) in terms.into_iter().zip(io.draw(group.len())?) {
                sum += v * a;
                for (x, v) in weight.iter_mut().zip(c) {
                    *x += a * v;
                }
            }
            let term = io.dot(sum, weight, || witness.unwrap())?;
            let prefix = self.input.row_bits() - vars;
            let index = start / group[0].shape.rows;
            let point = (0..prefix)
                .rev()
                .map(|i| F::from_bool(index & (1 << i) != 0))
                .chain(row)
                .chain(term.point)
                .collect();
            claims.push(Evaluation { point, ..term });
        }
        Ok(claims)
    }
}
