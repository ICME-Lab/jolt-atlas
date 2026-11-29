use crate::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SoftmaxMask {
    Full,
    Causal,
}

#[derive(Clone, Copy)]
pub struct SoftmaxTables<'a> {
    pub probabilities: &'a [i32],
    pub sums: &'a [i32],
    pub limit: i32,
}

#[derive(Clone, Copy)]
pub(crate) struct Tile {
    pub(crate) row: usize,
    pub(crate) col: usize,
    pub(crate) size: usize,
}

impl Tile {
    fn visit(self, n: usize, mask: SoftmaxMask, dst: &mut Vec<Self>) {
        let Self { row, col, size } = self;
        let causal = mask == SoftmaxMask::Causal;
        if row >= n || col >= n || causal && col >= row + size {
            return;
        }
        if size <= 64 || size <= 512 && (!causal || col + size - 1 <= row) {
            dst.push(self);
        } else {
            let size = size / 2;
            for row in [row, row + size] {
                for col in [col, col + size] {
                    Self { row, col, size }.visit(n, mask, dst);
                }
            }
        }
    }
    pub(crate) fn at(self, i: usize) -> (usize, usize) {
        (self.row + i / self.size, self.col + i % self.size)
    }
    pub(crate) fn local(self, r: &[F], c: &[F]) -> (F, Vec<F>) {
        let at = r.len() - self.size.ilog2() as usize;
        let (p, r) = r.split_at(at);
        let (q, c) = c.split_at(at);
        let w = basis(p)[self.row / self.size] * basis(q)[self.col / self.size];
        (w, [r, c].concat())
    }
}

pub(crate) struct Softmax<'a> {
    pub(crate) shape: Shape,
    pub(crate) mask: SoftmaxMask,
    pub(crate) tables: SoftmaxTables<'a>,
    pub(crate) radix: u128,
    pub(crate) slack: u8,
    pub(crate) tiles: Vec<Tile>,
}
pub(crate) struct SoftValues {
    pub(crate) score: Vec<i32>,
    pub(crate) rem: Vec<u32>,
    pub(crate) rows: Vec<[i64; 3]>,
    pub(crate) excess: Option<Vec<i64>>,
    pub(crate) p: Vec<i32>,
    pub(crate) address: Vec<u32>,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct TileTrace {
    pub(crate) key: Lookup,
    pub(crate) score: Option<Slot>,
    pub(crate) excess: Slot,
    pub(crate) rem: Slot,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct SoftTrace {
    pub(crate) tiles: Vec<TileTrace>,
    #[serde(with = "trace_array")]
    pub(crate) rows: Option<Vec<[i64; 3]>>,
    pub(crate) stats: [Slot; 3],
}

pub(crate) fn softmax_relation(
    v: &[F],
    a: &[F],
    last: F,
    radix: F,
    limit: F,
    zero_p: F,
    zero_t: F,
) -> F {
    let one = F::one();
    let &[i, p, t, overflow, below, above, mask, first, pv, spot, stat] = v else {
        unreachable!()
    };

    let clamp = a[0] * overflow * (last - i) + (one - mask) * (a[1] * i + a[2] * overflow);
    let sums = first * (below - limit - radix * (above + limit + one)) + t + mask * zero_t;
    pv * (p + mask * zero_p) + spot * clamp + a[3] * stat * sums
}

impl<'a> Softmax<'a> {
    pub(crate) fn new(rows: usize, mask: SoftmaxMask, t: SoftmaxTables<'a>) -> Result<Self> {
        let shape = Shape::new(rows, rows)?;
        let size = t.sums.len();
        if size < 2
            || !size.is_power_of_two()
            || size != t.probabilities.len()
            || !(1..i32::MAX).contains(&t.limit)
            || t.sums.iter().any(|&v| v < 0)
            || t.sums.windows(2).any(|p| p[0] < p[1])
            || t.sums[size - 2] != t.sums[size - 1]
            || rows as u128 * t.sums[size - 1] as u128 > t.limit as u128
        {
            return Err("invalid Softmax table");
        }
        let width = rows as u128 * (t.limit + 1).max(t.sums[0]) as u128;
        let slack = (width.ilog2() + 2) as u8;
        if slack > 55 {
            return Err("Softmax range exceeds field");
        }
        let radix = (width + (1 << slack) + t.limit as u128).next_power_of_two();
        let mut tiles = Vec::new();
        Tile {
            row: 0,
            col: 0,
            size: shape.stride(),
        }
        .visit(rows, mask, &mut tiles);
        Ok(Self {
            shape,
            mask,
            tables: t,
            radix,
            slack,
            tiles,
        })
    }
    pub(crate) fn columns(&self, i: usize) -> usize {
        if i >= self.shape.rows {
            0
        } else if self.mask == SoftmaxMask::Causal {
            i + 1
        } else {
            self.shape.cols
        }
    }
    pub(crate) fn eval(
        &self,
        bits: u32,
        dot: impl Fn(usize, usize) -> i128 + Sync,
    ) -> Result<SoftValues> {
        let n = self.shape.rows;
        let mut score = vec![0; n * n];
        let mut rem = vec![0; n * n];
        score
            .par_chunks_mut(n)
            .zip(rem.par_chunks_mut(n))
            .enumerate()
            .try_for_each(|(i, (row, rem))| {
                for j in 0..self.columns(i) {
                    let x = dot(i, j);
                    row[j] = i32::try_from(x >> bits).map_err(|_| "QK score exceeds i32")?;
                    rem[j] = (x & ((1 << bits) - 1)) as u32;
                }
                Ok(())
            })?;
        let limit = i64::from(self.tables.limit);
        let last = (self.tables.sums.len() - 1) as i64;
        let entry = |i: i64| {
            if i < 0 {
                limit + 1
            } else {
                i64::from(self.tables.sums[i as usize])
            }
        };
        let rows: Vec<_> = score
            .par_chunks(n)
            .enumerate()
            .map(|(i, row)| {
                let row = &row[..self.columns(i)];
                let max = i64::from(*row.iter().max().unwrap());
                let (mut lo, mut hi) = (max, max + last);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let good = row
                        .iter()
                        .try_fold(0, |sum, &v| {
                            // The search starts at the maximum score in this row.
                            let address = (mid - i64::from(v)).min(last) as usize;
                            let sum = sum + i64::from(self.tables.sums[address]);
                            (sum <= limit).then_some(sum)
                        })
                        .is_some();
                    if good {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                let sum = |earlier: i64| {
                    row.iter()
                        .map(|&v| entry((lo - i64::from(v)).min(last) - earlier))
                        .sum::<i64>()
                };
                [lo, limit - sum(0), sum(1) - limit - 1]
            })
            .collect();
        let mut p = vec![0; n * n];
        let mut extra = vec![0; n * n];
        let mut address = vec![0; self.shape.len()];
        p.par_chunks_mut(n)
            .zip(extra.par_chunks_mut(n))
            .zip(address.par_chunks_mut(self.shape.stride()))
            .zip(score.par_chunks(n))
            .zip(rows.par_iter())
            .enumerate()
            .for_each(|(i, ((((p, excess), address), score), row))| {
                for j in 0..self.columns(i) {
                    let difference = row[0] - i64::from(score[j]);
                    let value = difference.min(last);
                    address[j] = value as u32;
                    excess[j] = difference - value;
                    p[j] = self.tables.probabilities[value as usize];
                }
            });
        let excess = extra.iter().any(|&x| x != 0).then_some(extra);
        Ok(SoftValues {
            score,
            rem,
            rows,
            excess,
            p,
            address,
        })
    }
    pub(crate) fn record(
        &self,
        a: &mut Advice,
        bits: u32,
        check: bool,
        w: Option<SoftValues>,
    ) -> Result<SoftTrace> {
        let n = self.shape.rows;
        let stride = self.shape.stride();
        let value = || w.as_ref().unwrap();
        let mut tiles = Vec::with_capacity(self.tiles.len());
        for &tile in &self.tiles {
            let shape = Shape::new(tile.size, tile.size)?;
            let live = |j| {
                let (r, c) = tile.at(j);
                (r < n && c < n).then_some(r * n + c)
            };
            let key = Lookup::record(a, shape, self.tables.sums.len(), |i| {
                let (r, c) = tile.at(i);
                value().address[r * stride + c]
            })?;
            let excess = a.column(shape, Width::Unsigned(34), |i| {
                i128::from(
                    live(i)
                        .and_then(|j| value().excess.as_ref().map(|x| x[j]))
                        .unwrap_or(0),
                )
            })?;
            let rem = a.column(shape, Width::Unsigned(bits as u8), |i| {
                i128::from(live(i).map_or(0, |j| value().rem[j]))
            })?;
            let score = check
                .then(|| {
                    a.column(shape, Width::Signed(32), |i| {
                        i128::from(live(i).map_or(0, |j| value().score[j]))
                    })
                })
                .transpose()?;
            tiles.push(TileTrace {
                key,
                score,
                excess,
                rem,
            });
        }
        let shape = Shape::new(n, 1)?;
        let widths = [
            Width::Signed(34),
            Width::Unsigned(self.slack),
            Width::Unsigned(self.slack),
        ];
        let stats = a.columns(shape, widths, |i, j| i128::from(value().rows[j][i]))?;
        let rows = w.map(|w| w.rows);
        Ok(SoftTrace { tiles, rows, stats })
    }
    pub(crate) fn reverse(
        &self,
        io: &mut Channel<'_, '_>,
        requests: &mut Requests,
        reads: &mut Reads<'a>,
        w: &SoftTrace,
        claim: F,
        row: &[F],
        value: Option<&[F]>,
        bits: u32,
    ) -> Result<(Evaluation, Evaluation)> {
        let s = self.shape;
        let n = s.len();
        let stride = s.stride();
        let advice = io.advice();
        let table = Table::Soft(self.tables, self.radix);
        // Expand only the active head; stored layer traces keep no duplicate overflow matrix.
        let decoded = advice.map(|a| {
            let mut codes = vec![0u32; n];
            let mut overflow = w
                .tiles
                .iter()
                .any(|t| a.slots[t.excess.0].width.bits() != 0)
                .then(|| vec![0i64; n]);
            for (&tile, w) in self.tiles.iter().zip(&w.tiles) {
                for i in 0..tile.size * tile.size {
                    let (r, c) = tile.at(i);
                    codes[r * stride + c] = w.key.code(a, i) as u32;
                    if let Some(x) = &mut overflow {
                        x[r * stride + c] = a.read(w.excess, i) as i64;
                    }
                }
            }
            (codes, overflow)
        });
        let codes = decoded.as_ref().map(|x| &x.0);
        let eval = |r: usize, c: usize, code: u32| -> (F, F) {
            if c >= self.columns(r) {
                return (F::zero(), F::zero());
            }
            let overflow = decoded
                .as_ref()
                .unwrap()
                .1
                .as_ref()
                .map_or(0, |x| x[r * stride + c]);
            let score = w.rows.as_ref().unwrap()[r][0] - i64::from(code) - overflow;
            (F::from_i64(score), F::from_i64(overflow))
        };
        let draw = io.draw(s.vars() + s.row_bits() + 4)?;
        let (spot, extra) = draw.split_at(s.vars());
        let (stat, a) = extra.split_at(s.row_bits());
        let limit = F::from_i32(self.tables.limit);
        let one = F::one();
        let radix = F::from_u128(self.radix);
        let last = F::from_u64(table.len() as u64 - 1);
        let zero_p = F::from_i32(self.tables.probabilities[0]);
        let zero_t = F::from_i32(self.tables.sums[0]) + radix * (limit + one);
        let relation = |v: &[F]| softmax_relation(v, a, last, radix, limit, zero_p, zero_t);
        let mut stats = basis(stat);
        stats[s.rows..].fill(F::zero());
        let stat_column = |i: usize| {
            let mut col: Vec<_> = w
                .rows
                .as_ref()
                .unwrap()
                .iter()
                .map(|r| F::from_i64(r[i]))
                .collect();
            col.resize(stride, F::zero());
            col
        };
        let (end, columns) = io.fold(
            statement(claim, s.vars(), 3),
            &[0, 1, 2, 3, 4, 5],
            || {
                let c = codes.as_ref().unwrap();
                vec![
                    Column::read(n, |i| F::from_u32(c[i])),
                    Column::read(n, |i| table.get(c[i] as usize)[0]),
                    Column::read(n, |i| table.get(c[i] as usize)[1]),
                    Column::read(n, |i| eval(i / stride, i % stride, c[i]).1),
                    Column::repeat(n, stride, stat_column(1)),
                    Column::repeat(n, stride, stat_column(2)),
                    Column::read(n, |i| F::from_bool(i % stride < self.columns(i / stride))),
                    Column::repeat(n, 1, (0..stride).map(|i| F::from_bool(i == 0)).collect()),
                    Column::Tensor(basis(row), value.unwrap().to_vec()),
                    Column::repeat(n, 1, basis(spot)),
                    Column::repeat(n, stride, stats.clone()),
                ]
            },
            relation,
        )?;
        let point = end.challenges;
        let (r, c) = s.point(&point);
        let cw = basis(c);
        let [v] = io.values(|| [inner(&cw, value.unwrap())])?;
        let mut prefix = vec![F::zero()];
        for x in cw {
            prefix.push(*prefix.last().unwrap() + x);
        }
        let rw = basis(r);
        let row_weights: Vec<_> = rw
            .iter()
            .enumerate()
            .map(|(i, &x)| x * prefix[self.columns(i)])
            .collect();
        let [index, p, t, overflow, below, above]: [F; 6] = columns.try_into().unwrap();
        let public = [
            index,
            p,
            t,
            overflow,
            below,
            above,
            row_weights.iter().copied().sum(),
            prefix[1],
            same_point(row, r) * v,
            same_point(spot, &point),
            inner(&rw, &stats),
        ];
        if end.output_claim != relation(&public) {
            return Err("invalid terminal Softmax");
        }
        ask(requests, w.stats[1], r, below);
        ask(requests, w.stats[2], r, above);
        let points: Vec<_> = self.tiles.iter().map(|tile| tile.local(r, c)).collect();
        let values = advice.map(|a| {
            self.tiles
                .par_iter()
                .zip(&w.tiles)
                .zip(&points)
                .map(|((&tile, t), (_, p))| {
                    let (rr, cc) = p.split_at(tile.size.ilog2() as usize);
                    let c = basis(cc);
                    let mut sums = [F::zero(); 6];
                    let codes = codes.as_ref().unwrap();
                    for (x, w_r) in basis(rr).into_iter().enumerate() {
                        let mut row = [F::zero(); 6];
                        for (y, &w_c) in c.iter().enumerate() {
                            let (r, c) = tile.at(x * tile.size + y);
                            let code = codes[r * stride + c];
                            let [p, u] = table.get(code as usize);
                            let (score, over) = eval(r, c, code);
                            let rem = a.read(t.rem, x * tile.size + y) as u32;
                            for (s, v) in row.iter_mut().zip([
                                score,
                                F::from_u32(code),
                                p,
                                u,
                                over,
                                F::from_u32(rem),
                            ]) {
                                *s += w_c * v;
                            }
                        }
                        for (s, v) in sums.iter_mut().zip(row) {
                            *s += w_r * v;
                        }
                    }
                    sums
                })
                .collect::<Vec<_>>()
        });
        let mut sum = [F::zero(); 6];
        for (i, (tile, (factor, p))) in w.tiles.iter().zip(points).enumerate() {
            let values = io.values(|| values.as_ref().unwrap()[i])?;
            for (s, v) in sum.iter_mut().zip(values) {
                *s += factor * v;
            }
            let [score, index, pv, table_value, overflow, rem] = values;
            if let Some(slot) = tile.score {
                ask(requests, slot, &p, score);
            }
            ask(requests, tile.excess, &p, overflow);
            ask(requests, tile.rem, &p, rem);
            reads.push(TableRead {
                table,
                key: tile.key.clone(),
                point: p,
                values: [index, pv, table_value],
            });
        }
        if sum[1..5] != [index, p, t, overflow] {
            return Err("invalid Softmax tile values");
        }
        let shift = io.dot(sum[0] + index + overflow, row_weights, || stat_column(0))?;
        ask(requests, w.stats[0], &shift.point, shift.value);
        let column = at(c, v);
        Ok((
            Evaluation {
                point,
                value: sum[0] * F::from_u64(1 << bits) + sum[5],
            },
            column,
        ))
    }
}
