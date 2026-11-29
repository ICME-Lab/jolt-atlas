use crate::*;

#[derive(Clone)]
pub struct GreedyConfig {
    pub positions: Range<usize>,
}

pub(crate) struct Greedy<'a> {
    cfg: &'a GreedyConfig,
    input: Shape,
    weights: &'a [i32],
}

pub(crate) struct Margins {
    row: usize,
    col: usize,
    shape: Shape,
    gap: Slot,
}

fn aligned(mut range: Range<usize>, max: usize) -> impl Iterator<Item = (usize, usize)> {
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

fn block_weight(point: &[F], start: usize, bits: usize) -> F {
    let prefix = point.len() - bits;
    point[..prefix]
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            if start & (1 << (point.len() - 1 - i)) == 0 {
                F::one() - r
            } else {
                r
            }
        })
        .product()
}

impl<'a> Greedy<'a> {
    pub(crate) fn new(cfg: &'a GreedyConfig, input: Shape, weights: &'a [i32]) -> Result<Self> {
        if cfg.positions.is_empty() || cfg.positions.end > input.rows {
            return Err("invalid greedy range");
        }
        Ok(Self {
            cfg,
            input,
            weights,
        })
    }
    fn weight(&self, token: usize) -> &[i32] {
        &self.weights[token * self.input.cols..][..self.input.cols]
    }
    fn selected(&self, ids: &[usize], next: Option<usize>) -> Result<Vec<usize>> {
        if next.is_some() != (self.cfg.positions.end == self.input.rows) {
            return Err("next token does not match checked range");
        }
        self.cfg
            .positions
            .clone()
            .map(|t| {
                let token = ids
                    .get(t + 1)
                    .copied()
                    .or(next)
                    .ok_or("missing reply token")?;
                if token >= self.weights.len() / self.input.cols {
                    return Err("reply token outside vocabulary");
                }
                Ok(token)
            })
            .collect()
    }
    pub(crate) fn next(&self, x: &[i32]) -> Option<usize> {
        if self.cfg.positions.end != self.input.rows {
            return None;
        }
        let row = &x[(self.input.rows - 1) * self.input.cols..];
        self.weights
            .par_chunks_exact(self.input.cols)
            .enumerate()
            .map(|(id, w)| (id, dot_i32(row, w, false)))
            .max_by(|(i, a), (j, b)| a.cmp(b).then_with(|| j.cmp(i)))
            .map(|(id, _)| id)
    }
    pub(crate) fn record(
        &self,
        a: &mut Advice,
        ids: &[usize],
        next: Option<usize>,
        values: Option<&[i32]>,
    ) -> Result<Vec<Margins>> {
        let selected = self.selected(ids, next)?;
        let chosen = values.map(|x| {
            self.cfg
                .positions
                .clone()
                .zip(&selected)
                .map(|(r, &id)| {
                    dot_i32(
                        &x[r * self.input.cols..][..self.input.cols],
                        self.weight(id),
                        false,
                    )
                })
                .collect::<Vec<_>>()
        });
        let mut margins = Vec::new();
        for (row, n) in aligned(self.cfg.positions.clone(), 32) {
            for (col, m) in aligned(0..self.weights.len() / self.input.cols, 1 << 14) {
                let shape = Shape::new(n, m)?;
                // At most 32 x 16,384 wide integers are live; packed columns go to disk.
                let gap = values.map(|x| {
                    (0..shape.cells())
                        .into_par_iter()
                        .map(|i| {
                            let r = row + i / m;
                            let v = col + i % m;
                            let chosen = chosen.as_ref().unwrap()[r - self.cfg.positions.start];
                            let score = dot_i32(
                                &x[r * self.input.cols..][..self.input.cols],
                                self.weight(v),
                                false,
                            );
                            chosen - score - i128::from(v < selected[r - self.cfg.positions.start])
                        })
                        .collect::<Vec<_>>()
                });
                if gap.as_ref().is_some_and(|v| v.iter().any(|&v| v < 0)) {
                    return Err("reply token is not the greedy choice");
                }
                let gap = a.column(shape, Width::Unsigned(65), |i| gap.as_ref().unwrap()[i])?;
                margins.push(Margins {
                    row,
                    col,
                    shape,
                    gap,
                });
            }
        }
        Ok(margins)
    }
    // D[t,v] = <h[t], W[selected[t]] - W[v]> - [v < selected[t]].
    // BitZ bounds D >= 0. A shared row/vocabulary point batches all tiles.
    // One Sumcheck proves its evaluation and returns one claim on h.
    pub(crate) fn reverse(
        &self,
        io: &mut Channel<'_, '_>,
        requests: &mut Requests,
        margins: &[Margins],
        ids: &[usize],
        next: Option<usize>,
        values: Option<&[i32]>,
    ) -> Result<Vec<Evaluation>> {
        let selected = self.selected(ids, next)?;
        let vocab = self.weights.len() / self.input.cols;
        let vb = vocab.next_power_of_two().ilog2() as usize;
        let draw = io.draw(self.input.row_bits() + vb)?;
        let (row, col) = draw.split_at(self.input.row_bits());
        let rw = basis(row);
        let cw = basis(col);
        let mut prefix = vec![F::zero()];
        for &v in &cw[..vocab] {
            prefix.push(*prefix.last().unwrap() + v);
        }
        let mut sum = F::zero();
        let advice = io.advice();
        for b in margins {
            let rb = b.shape.row_bits();
            let cb = b.shape.vars() - rb;
            let point = [&row[row.len() - rb..], &col[col.len() - cb..]].concat();
            let [gap] = io.values(|| {
                [b.shape.eval_by(&point, |r, c| {
                    advice.unwrap().read(b.gap, r * b.shape.cols + c) as i128
                })]
            })?;
            sum += block_weight(row, b.row, rb) * block_weight(col, b.col, cb) * gap;
            ask(requests, b.gap, &point, gap);
        }
        for (i, &id) in self.cfg.positions.clone().zip(&selected) {
            sum += rw[i] * prefix[id];
        }
        let mass = prefix[vocab];
        let mut mixture = vec![F::zero(); self.input.stride()];
        project_rows(&mut mixture, self.weights, self.input.cols, &cw[..vocab]);
        let public = |r: usize, c: usize| {
            if !self.cfg.positions.contains(&r) || c >= self.input.cols {
                return F::zero();
            }
            F::from_i32(self.weight(selected[r - self.cfg.positions.start])[c]) * mass - mixture[c]
        };
        let (end, claims) = io.fold(
            statement(sum, self.input.vars(), 3),
            &[0],
            || {
                vec![
                    Column::read(self.input.len(), |i| self.input.value(values.unwrap(), i)),
                    Column::repeat(self.input.len(), self.input.stride(), rw.clone()),
                    Column::read(self.input.len(), |i| {
                        public(i / self.input.stride(), i % self.input.stride())
                    }),
                ]
            },
            |v| v[0] * v[1] * v[2],
        )?;
        let (rr, cc) = self.input.point(&end.challenges);
        let r = basis(rr);
        let c = basis(cc);
        let value: F = self
            .cfg
            .positions
            .clone()
            .map(|i| {
                r[i] * (affine_sum(
                    &c[..self.input.cols],
                    self.weight(selected[i - self.cfg.positions.start]),
                ) * mass
                    - inner(&c, &mixture))
            })
            .sum();
        if end.output_claim != claims[0] * same_point(row, rr) * value {
            return Err("invalid terminal greedy relation");
        }
        Ok(vec![Evaluation {
            point: end.challenges,
            value: claims[0],
        }])
    }
}
