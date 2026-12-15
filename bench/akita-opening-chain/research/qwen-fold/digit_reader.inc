// I0177. A paired digit run starts at h. Its k-th digit at time i
// has absolute plane h + l*(i-a) + k. Keep both carry and table index.
mod digit_reader {
    use super::*;

    #[derive(Default)]
    pub(super) struct Plan {
        runs: Vec<(usize, usize, usize, usize, E)>,
        selected: Vec<E>,
        extra: Vec<E>,
        live: usize,
        gamma: E,
        time: Vec<E>,
        pub(super) compare: bool,
    }

    fn bit_weight(x: E, b: usize) -> E {
        if b & 1 == 1 {
            x
        } else {
            E::one() - x
        }
    }
    // The subtraction borrow at the top bit selects i < bound. The
    // carry at that bit belongs to the absolute high plane address.
    fn below(x: &[E], y: &[E], base: usize, l: usize, bound: usize) -> [E; 10] {
        if bound == 0 {
            return [E::zero(); 10];
        }
        assert!(bound <= 1 << x.len() && x.len() <= y.len() && (1..=9).contains(&l));
        let mut cur = [[E::zero(); 2]; 10];
        for (k, w) in cur[..l].iter_mut().enumerate() {
            w[0] = ext(scalar(1 << (3 * k)));
        }
        for (j, &xi) in x.iter().enumerate() {
            let mut next = [[E::zero(); 2]; 10];
            let z = (base >> j) & 1;
            let t = (bound >> j) & 1;
            for b in 0..2 {
                let xb = bit_weight(xi, b);
                let factor = [xb * bit_weight(y[j], 0), xb * y[j]];
                for (c, old) in cur[..=l].iter().enumerate() {
                    let r = c + z + l * b;
                    for (borrow, &mass) in old.iter().enumerate() {
                        next[r / 2][usize::from(b < t + borrow)] += mass * factor[r % 2];
                    }
                }
            }
            cur = next;
        }
        std::array::from_fn(|i| cur[i][1] + if bound == 1 << x.len() { cur[i][0] } else { E::zero() })
    }

    impl Plan {
        pub(super) fn new(paired: bool, prover: bool, time: &[E], gamma: E) -> Result<Option<Self>> {
            if prover {
                return Ok(None);
            }
            match std::env::var("AKITA_DIGIT_READER").as_deref() {
                Ok(mode @ ("terminal" | "compare")) if paired => Ok(Some(Self {
                    time: time.to_vec(),
                    gamma,
                    compare: mode == "compare",
                    ..Self::default()
                })),
                Ok("fold") | Err(std::env::VarError::NotPresent) => Ok(None),
                _ => Err("digit reader requires a paired layout".into()),
            }
        }
        pub(super) fn push(&mut self, start: usize, l: usize, a: usize, b: usize, tag: E) {
            assert_eq!(start, self.live);
            self.runs.push((start, l, a, b, tag));
            self.live += l * (b - a);
        }
        pub(super) fn representatives(&mut self, start: usize, weights: Vec<E>, tags: &[E]) {
            self.selected = weights;
            for (t, &tag) in tags.iter().enumerate() {
                self.push(start + 9 * t * self.selected.len(), 9, 0, self.selected.len(), tag);
            }
        }
        pub(super) fn extra(&mut self, weights: Vec<E>, tag: E) {
            self.push(self.live, 9, 0, weights.len(), tag);
            self.extra = weights;
        }
        pub(super) fn check_size(&self, used: usize, capacity: usize) -> Result<()> {
            if self.live != used || used > capacity {
                return Err("digit run length".into());
            }
            Ok(())
        }
        pub(super) fn eval(&self, y: &[E], plane: &[E], count: usize) -> Result<Vec<[E; 2]>> {
            let timer = std::time::Instant::now();
            let q = self.time.len();
            if q > y.len() || plane.len() != PLANES || (1usize << y.len()) != PLANES || self.live > PLANES * count {
                return Err("digit plane dimensions".into());
            }
            let high = sc::equality(&y[q..]);
            let mut out = vec![[E::zero(); 2]; count];
            let mut cache = std::collections::BTreeMap::new();
            for &(start, l, a, b, tag) in &self.runs {
                if l == 9 && !self.selected.is_empty() {
                    // The cover has an irregular subset of time positions.
                    let weights = if !self.extra.is_empty() && start + 9 * self.extra.len() == self.live {
                        &self.extra
                    } else {
                        &self.selected
                    };
                    for (s, &weight) in weights.iter().enumerate() {
                        let v = start + 9 * s;
                        for k in 0..9 {
                            out[(v + k) / PLANES][0] +=
                                tag * weight * ext(scalar(1 << (3 * k))) * plane[(v + k) % PLANES];
                        }
                    }
                    continue;
                }
                let origin = start.checked_sub(l * a).ok_or("negative digit origin")?;
                let low = origin % (1 << q);
                let masses = cache.entry((l, low, a, b)).or_insert_with(|| {
                    let upper = below(&self.time, y, low, l, b);
                    let lower = below(&self.time, y, low, l, a);
                    std::array::from_fn::<E, 10, _>(|c| upper[c] - lower[c])
                });
                for (carry, &mass) in masses[..=l].iter().enumerate() {
                    if mass.is_zero() {
                        continue;
                    }
                    let h = (origin >> q) + carry;
                    let dst = out.get_mut(h / high.len()).ok_or("digit destination")?;
                    dst[0] += tag * mass * high[h % high.len()];
                }
            }
            for (i, item) in out.iter_mut().enumerate() {
                let live = self.live.saturating_sub(i * PLANES).min(PLANES);
                item[1] = if live == 0 {
                    self.gamma
                } else if live == PLANES {
                    E::zero()
                } else {
                    self.gamma * plane[live..].iter().copied().fold(E::zero(), |a, b| a + b)
                };
            }
            eprintln!(
                "digit runs {} {} {} {} {} {} {}",
                self.live,
                count,
                self.runs.len(),
                cache.len(),
                self.selected.len(),
                timer.elapsed().as_nanos(),
                self.compare as u8
            );
            Ok(out)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        fn point(n: usize, case: usize) -> Vec<E> {
            (0..n)
                .map(|i| match case {
                    0 => E::new(scalar(13 * i as i64 - 7), scalar(3 - 29 * i as i64)),
                    1 => E::zero(),
                    2 => E::one(),
                    _ => ext(scalar(((i + case) % 2) as i64)),
                })
                .collect()
        }
        #[test]
        fn affine_planes() -> Result<()> {
            for seed in 0..4 {
                let x = point(10, seed);
                let y = point(14, seed);
                let time = sc::equality(&x);
                let plane = sc::equality(&y);
                let mut p = Plan {
                    time: x,
                    gamma: ext(scalar(5)),
                    ..Plan::default()
                };
                let mut values = vec![E::zero(); 3 * PLANES];
                let mut index = 0;
                for (l, a, b) in [
                    (3, 0, 1024),
                    (5, 0, 1024),
                    (3, 5, 20),
                    (9, 23, 1024),
                    (9, 3, 4),
                    (9, 999, 1024),
                    (9, 0, 1024),
                ] {
                    let tag = ext(scalar(5 + index as i64));
                    p.push(index, l, a, b, tag);
                    for &mass in &time[a..b] {
                        for k in 0..l {
                            values[index] = tag * mass * ext(scalar(1 << (3 * k)));
                            index += 1;
                        }
                    }
                }
                assert_eq!(index, p.live);
                let actual = p.eval(&y, &plane, 3)?;
                for (i, v) in values.chunks_exact(PLANES).enumerate() {
                    assert_eq!(actual[i][0], dot(v, &plane));
                    let start = index.saturating_sub(i * PLANES).min(PLANES);
                    assert_eq!(actual[i][1], p.gamma * plane[start..].iter().copied().sum::<E>());
                }
            }
            Ok(())
        }
    }
}
