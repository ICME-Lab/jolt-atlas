// I0159. Each quotient plane has exactly two linear coefficients.
// Only the first two quotient slots carry tables during the rounds.
// Restore the individual values, in order, before sending any of them.
fn coordinates(x: E) -> [u64; 2] {
    x.coeffs.map(|v| v.to_canonical_u64())
}

impl Book {
    fn active_planes(&self) -> usize {
        if self.projected {
            U + 2
        } else {
            self.forms.len()
        }
    }

    fn project_planes(&mut self, l: &Layer, t: usize) -> std::result::Result<(), &'static str> {
        const TILE: usize = 256;
        let n = t * D;
        let w = &self.packed;
        if w.len() != 2
            || w.iter().any(|p| p.weight.len() != t / 16)
            || self.forms[U..]
                .iter()
                .any(|f| !f.lin.is_empty() || !f.square.is_empty() || f.rot != E::zero())
        {
            return Err("unexpected quotient reader");
        }
        let weights: Vec<_> = w[0]
            .weight
            .iter()
            .zip(&w[1].weight)
            .map(|(&a, &b)| [coordinates(a), coordinates(b)])
            .collect();
        let src = &l.words[U * n..];
        debug_assert_eq!(src.len(), n * weights.len());
        debug_assert_eq!(n % TILE, 0);
        let mut out = [Vec::with_capacity(n), Vec::with_capacity(n)];
        // One scan of all the signed planes. Tile the short dimension so the
        // two wide sums are only live for 256 adjacent cells at a time.
        for start in (0..n).step_by(TILE) {
            let mut sum = [[[0i128; 2]; 2]; TILE];
            for (plane, weights) in src.chunks_exact(n).zip(&weights) {
                for (dst, &word) in sum.iter_mut().zip(&plane[start..start + TILE]) {
                    accumulate(&mut dst[0], weights[0], i64::from(word));
                    accumulate(&mut dst[1], weights[1], i64::from(word));
                }
            }
            for [a, b] in sum {
                out[0].push(finish_wide(a));
                out[1].push(finish_wide(b));
            }
        }
        for (dst, src) in self.forms[U..].iter_mut().zip(out) {
            dst.folded = src;
        }
        self.projected = true;
        Ok(())
    }

    fn ordered_values(&mut self, l: &Layer, t: usize, eq: &[[u64; 2]]) {
        // F0784, F0787 and F0790. This second scan replaces all the
        // individual per-plane folds. No terminal value is inferred from
        // the two projections.
        debug_assert!(self.projected);
        debug_assert_eq!(eq.len(), t * D);
        for (f, plane) in self.forms[U..].iter_mut().zip(l.words[U * t * D..].chunks_exact(t * D)) {
            let mut total = [0i128; 2];
            for (&x, &weight) in plane.iter().zip(eq) {
                accumulate(&mut total, weight, i64::from(x));
            }
            f.folded = vec![finish_wide(total)];
        }
        self.projected = false;
    }
}

#[cfg(test)]
mod plane_tests {
    use super::*;

    fn e(k: usize) -> E {
        E::new(scalar(97 * k as i64 - 919), scalar(738 - 851 * k as i64))
    }

    #[test]
    fn maximum_dot() {
        let p = u64::MAX - 58;
        for x in [i16::MIN, i16::MAX] {
            let mut sum = [0i128; 2];
            for _ in 0..131072 {
                accumulate(&mut sum, [p - 1, p - 2], i64::from(x))
            }
            let want = scalar(-131072 * i64::from(x));
            assert_eq!(finish_wide(sum), E::new(want, want + want));
        }
    }

    #[test]
    fn messages_and_order() -> Result<()> {
        let t = 64;
        let n = t * D;
        let mut l = Layer::new(vec![]);
        let mut words = vec![0; U * n];
        words.extend((0..n * t / 16).map(|i| match i % 5 {
            0 => i16::MIN,
            1 => i16::MAX,
            _ => (i * 3137 + 11) as i16,
        }));
        l.words = Arc::new(words);
        let setup = || {
            let mut b = Book::new(t);
            for j in 0..2 {
                let x: Vec<_> = (0..bits(8 * t * t)).map(|k| e(k + 105 * j)).collect();
                b.quotient(t, &x, e(201 + j));
            }
            b.trig = vec![E::zero(); n];
            for f in &mut b.forms[..Y] {
                f.square = vec![E::zero(); t];
            }
            b
        };
        let mut full = setup();
        let mut pair = setup();
        pair.project_planes(&l, t)?;
        let mut eq = vec![E::one()];
        let mut pt = vec![];
        for k in 0..bits(n) {
            let p = match k {
                0 | 7 => E::zero(),
                2 | 8 => E::one(),
                _ => e(20 + k),
            };
            assert_eq!(full.message(&l, t, k, &eq), pair.message(&l, t, k, &eq));
            pt.push(p);
            if k <= 2 {
                eq = sc::equality(&pt)
            }
            full.advance(&l, t, k, &eq, p);
            pair.advance(&l, t, k, &eq, p);
        }
        let repeated = [pair.forms[U].folded[0], pair.forms[U + 1].folded[0]];
        let weights = sc::equality(&pt).into_iter().map(coordinates).collect::<Vec<_>>();
        pair.ordered_values(&l, t, &weights);
        let mut values = Vec::new();
        for (a, b) in full.forms[U..].iter().zip(&pair.forms[U..]) {
            assert_eq!(a.folded, b.folded);
            values.push(a.folded[0])
        }
        for (p, y) in pair.packed.iter().zip(repeated) {
            assert_eq!(dot(&p.weight, &values), y);
        }
        let mut other = setup();
        other.forms[U].square.push(E::one());
        assert!(other.project_planes(&l, t).is_err());
        Ok(())
    }
}
