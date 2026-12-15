// I0158. For two adjacent layers a key pair uses one row per
// layer, except at the diagonal boundary or a relocated maximum.
// Use the original point order and the original source on exceptions.
pub(super) struct KeyPair<'a> {
    t: usize,
    z: E,
    layers: &'a [Layer],
    w: &'a [Weighted],
}

struct KeyRow {
    rows: [usize; 2],
    moved: [usize; 2],
    values: usize,
}

impl KeyRow {
    fn side(&self, r: usize, j: usize) -> Option<usize> {
        if 2 * j < r {
            Some(0)
        } else if 2 * j == r || self.moved.contains(&j) {
            None
        } else {
            Some(1)
        }
    }
}

impl<'a> KeyPair<'a> {
    pub(super) fn new(t: usize, z: E, layers: &'a [Layer], w: &'a [Weighted]) -> Self {
        Self { t, z, layers, w }
    }
    fn row(&self, i: usize) -> KeyRow {
        let t = self.t;
        let h = i / (t / 2);
        let r = i % (t / 2);
        let top = t - 1 - r;
        let moved = [0, 1].map(|k| (t - 1 - self.layers[k].keys(t, h)[top]) / 2);
        KeyRow {
            rows: [h * t + r, h * t + top],
            moved,
            values: (h / 2) * (t / 2),
        }
    }
    // The two query heads of a GQA group use the same V projection.
    // Cache one pair of adjacent values per orientation and KV head.
    fn projected<A>(&self, make: impl Fn(usize, E, E) -> A) -> Vec<[[A; 2]; 2]> {
        let t = self.t;
        (0..4 * t)
            .map(|k| {
                let head = k / (t / 2);
                let j = k % (t / 2);
                [0, 1].map(|side| {
                    [0, 1].map(|lane| {
                        let v = &self.w[lane].v[head * t..][..t];
                        if side == 0 {
                            make(j, v[2 * j], v[2 * j + 1])
                        } else {
                            make(j, v[t - 1 - 2 * j], v[t - 2 - 2 * j])
                        }
                    })
                })
            })
            .collect()
    }
    fn words(&self, lane: usize) -> &[i16] {
        &self.layers[lane].words[U * self.t * D..]
    }
}

impl FractionPairs for KeyPair<'_> {
    fn at(&self, k: usize) -> [Frac; 2] {
        [0, 1].map(|lane| self.w[lane].fraction(&self.layers[lane], self.z, k))
    }

    fn leading(&self, suffix: &[E], rho: E) -> E {
        let m = self.t / 2;
        let (key, row) = suffix.split_at(bits(m));
        let w = sc::equality(key);
        let rows = sc::equality(row);
        debug_assert_eq!(rows.len(), 16 * m);
        let dv = self.projected(|j, a, b| coordinates(w[j] * (b - a)));
        let units = w.iter().copied().map(coordinates).collect::<Vec<_>>();
        let [u, v] = [self.words(0), self.words(1)];
        rows.par_iter()
            .enumerate()
            .map(|(i, &mass)| {
                let info = self.row(i);
                let r = i % m;
                let mut sums = [[[0i128; 2]; 3]; 2];
                let mut out = E::zero();
                let x = &u[i * self.t..][..self.t];
                let y = &v[i * self.t..][..self.t];
                let d = &dv[info.values..][..m];
                for j in 0..m {
                    if let Some(side) = info.side(r, j) {
                        let a = i64::from(x[2 * j]) - i64::from(x[2 * j + 1]);
                        let b = i64::from(y[2 * j]) - i64::from(y[2 * j + 1]);
                        let total = &mut sums[side];
                        accumulate(&mut total[0], d[j][side][0], b);
                        accumulate(&mut total[1], d[j][side][1], a);
                        accumulate(&mut total[2], units[j], a * b);
                    } else {
                        let k = i * self.t + 2 * j;
                        let [a, b] = self.at(k);
                        let [c, d] = self.at(k + 1);
                        out += w[j] * Frac(c.0 - a.0, c.1 - a.1).merge(Frac(d.0 - b.0, d.1 - b.1)).mix(rho);
                    }
                }
                for (sum, at) in sums.into_iter().zip(info.rows) {
                    let [a, b, c] = sum.map(finish_wide);
                    out += self.w[0].s[at] * a + self.w[1].s[at] * b + rho * c;
                }
                mass * out
            })
            .reduce(E::zero, |a, b| a + b)
    }

    fn folded(&self, pairs: usize, alpha: E) -> Vec<Frac> {
        let mut result = vec![Frac(E::zero(), E::zero()); 2 * pairs];
        self.fold_into(&mut result, alpha);
        result
    }
}
impl KeyPair<'_> {
    fn fold_into(&self, result: &mut [Frac], alpha: E) {
        let t = self.t;
        let m = t / 2;
        debug_assert_eq!(result.len(), 32 * m * m);
        let values = self.projected(|_, a, b| a + alpha * (b - a));
        let words = [self.words(0), self.words(1)];
        result.par_chunks_exact_mut(t).enumerate().for_each(|(i, dst)| {
            let r = i % m;
            let info = self.row(i);
            let v = &values[info.values..][..m];
            for (j, slot) in dst.chunks_exact_mut(2).enumerate() {
                let k = i * t + 2 * j;
                if let Some(side) = info.side(r, j) {
                    let at = info.rows[side];
                    for lane in 0..2 {
                        let a = i64::from(words[lane][k]);
                        let b = i64::from(words[lane][k + 1]);
                        let d = scalar(a - b);
                        let den = self.z - el(a + H) + E::new(alpha.coeffs[0] * d, alpha.coeffs[1] * d);
                        let w = &self.w[lane];
                        slot[lane] = Frac(w.s[at] * (v[j][side][lane] - w.o[at]) + w.r[at], den);
                    }
                } else {
                    let [a, b] = self.at(k);
                    let [c, d] = self.at(k + 1);
                    slot[0] = a.line(c, alpha);
                    slot[1] = b.line(d, alpha);
                }
            }
        });
    }
}

// The high bit distinguishes pairs. The low bit still distinguishes
// the two children, so both coordinates of each child remain bound.
pub(super) struct KeyQuad<'a> {
    lane: [KeyPair<'a>; 2],
    size: usize,
}
impl<'a> KeyQuad<'a> {
    pub(super) fn new(t: usize, z: E, layers: &'a [Layer], tables: &'a [Weighted]) -> Self {
        let lane = std::array::from_fn(|k| KeyPair::new(t, z, &layers[2 * k..][..2], &tables[2 * k..][..2]));
        Self { lane, size: 8 * t * t }
    }
}
impl FractionPairs for KeyQuad<'_> {
    fn at(&self, i: usize) -> [Frac; 2] {
        self.lane[i / self.size].at(i % self.size)
    }
    fn leading(&self, suffix: &[E], rho: E) -> E {
        let (&u, local) = suffix.split_last().unwrap();
        let a = self.lane[0].leading(local, rho);
        let b = self.lane[1].leading(local, rho);
        a + u * (b - a)
    }
    fn folded(&self, pairs: usize, alpha: E) -> Vec<Frac> {
        debug_assert_eq!(pairs, self.size);
        let mut result = vec![Frac(E::zero(), E::zero()); 2 * pairs];
        for (lane, out) in self.lane.iter().zip(result.chunks_exact_mut(pairs)) {
            lane.fold_into(out, alpha);
        }
        result
    }
}

#[cfg(test)]
mod key_tests {
    use super::*;
    fn e(i: usize) -> E {
        E::new(scalar(23 * i as i64 - 911), scalar(2009 - 211 * i as i64))
    }
    #[test]
    fn signed_limit() {
        let p = (1i128 << 64) - 59;
        let n = 1i128 << 105;
        for i in [0, 1, p - 1, p, p + 1, 1 << 80, n - 1, 1 << 125, i128::MAX] {
            let x = F::from_u64((i % p) as u64);
            assert_eq!(finish_wide([i, -i]), E::new(x, -x));
        }
    }
    #[test]
    fn mirrored_pairs() {
        for t in [2, 4, 8, 64, 256] {
            let mut l: [_; 4] = std::array::from_fn(|_| Layer::new(vec![]));
            let mut tables: [_; 4] = std::array::from_fn(|_| Weighted::new(t));
            for lane in 0..4 {
                let a = &mut l[lane];
                a.peak = (0..16 * t)
                    .map(|i| {
                        let k = i % t;
                        match (i / t + lane) % 5 {
                            0 => k,
                            1 => 0,
                            2 => k / 2,
                            3 => k.saturating_sub(1),
                            _ => (k * 5 + 1) % (k + 1),
                        }
                    })
                    .collect();
                let mut words = vec![0i16; U * t * D];
                words.extend((0..8 * t * t).map(|i| match (i + lane) % 7 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    _ => (i * 1731 + lane * 491) as i16,
                }));
                a.words = Arc::new(words);
                a.shifts = vec![(0, 1008), (1, 32768), (7 + lane, 65536), (8 * t * t - 1 - lane, 1008)];
                let w = &mut tables[lane];
                let vec = |n, offset| (0..n * t).map(|k| e(k + offset + lane * 101)).collect();
                w.s = vec(16, 7);
                w.o = vec(16, 13);
                w.v = vec(8, 251);
                w.r = vec(16, 331);
            }
            let src = KeyPair::new(t, e(653), &l, &tables);
            let dense = |k| src.at(k);
            let pairs = 4 * t * t;
            for a in [E::zero(), E::one(), e(47)] {
                let mut suffix = (0..bits(pairs)).map(|i| e(i + 101)).collect::<Vec<_>>();
                suffix[0] = a;
                let rho = e(919);
                assert_eq!(dense.leading(&suffix, rho), src.leading(&suffix, rho));
                assert_eq!(dense.folded(pairs, a), src.folded(pairs, a));
                let four = KeyQuad::new(t, e(653), &l, &tables);
                let literal = |k: usize| {
                    let j = k / (8 * t * t) * 2;
                    [j, j + 1].map(|h| tables[h].fraction(&l[h], e(653), k % (8 * t * t)))
                };
                suffix.push(a);
                assert_eq!(literal.leading(&suffix, rho), four.leading(&suffix, rho));
                assert_eq!(literal.folded(2 * pairs, a), four.folded(2 * pairs, a));
                if t <= 64 {
                    let beta = e(977);
                    let marked = Marked {
                        inner: &four,
                        layers: &l,
                        size: 8 * t * t,
                        beta,
                    };
                    let full = |i: usize| {
                        let mut v = literal(i);
                        for (j, x) in v.iter_mut().enumerate() {
                            let layer = (i / (8 * t * t)) * 2 + j;
                            if l[layer].shifts.iter().any(|&(k, _)| k == i % (8 * t * t)) {
                                x.0 += beta;
                            }
                        }
                        v
                    };
                    for i in 0..4 * pairs {
                        assert_eq!(full(i), marked.at(i));
                    }
                    assert_eq!(full.leading(&suffix, rho), marked.leading(&suffix, rho));
                    assert_eq!(full.folded(2 * pairs, a), marked.folded(2 * pairs, a));
                }
            }
        }
    }
}
