// I0164. The last two weighted product messages start with eight
// 16-bit words instead of four shifted extension-factor pairs.
// For each suffix, the four adjacent pairs have indices 00,10,01,11.
struct LeafGrid {
    fast: [E; 2],
    diff: [E; 2],
    slow: [E; 3],
}

impl LeafGrid {
    fn new(words: &[u16], suffix: &[E], z: E) -> Self {
        debug_assert_eq!(words.len(), 8 << suffix.len());
        let cut = suffix.len().min(8);
        let low = sc::equality(&suffix[..cut])
            .into_iter()
            .map(coordinates)
            .collect::<Vec<_>>();
        let high = sc::equality(&suffix[cut..]);
        let block = low.len() * 8;
        // F0837–F0839. All signed products have magnitude below 2^34.
        // Each coordinate is reduced after at most 256 products.
        let chunk = |i: usize| {
            let mut sums = [[0_i128; 2]; 9];
            let rows = words[i * block..][..block].as_chunks::<8>().0;
            for (p, &weight) in rows.iter().zip(&low) {
                let [a, b, c, d, e, f, g, h] = p.map(i64::from);
                let terms = [
                    (c - a) * (d - b),
                    (g - e) * (h - f),
                    e * f - a * b,
                    e + f - a - b,
                    g * h - c * d,
                    g + h - c - d,
                    (e - a) * (f - b),
                    (g - c) * (h - d),
                    (g - e - c + a) * (h - f - d + b),
                ];
                for (out, v) in sums.iter_mut().zip(terms) {
                    accumulate(out, weight, v);
                }
            }
            sums.map(|v| finish_wide(v) * high[i])
        };
        let zero = || [E::zero(); 9];
        let [ka, kb, p, u, q, v, ha, hb, h] = if high.len() >= 16 {
            (0..high.len())
                .into_par_iter()
                .with_min_len(4)
                .map(chunk)
                .reduce(zero, plus)
        } else {
            (0..high.len()).map(chunk).fold(zero(), plus)
        };
        Self {
            fast: [ka, kb],
            diff: [p - z * u, q - z * v],
            slow: [ha, hb, h],
        }
    }

    fn first(&self, last: [E; 2], y: E) -> Quadratic {
        let [a, b] = last;
        let [p, q] = self.fast;
        Quadratic {
            a,
            d: b - a,
            k: p + y * (q - p),
        }
    }

    fn second(&self, r: E) -> Quadratic {
        // F0834. In a weighted round only d and k cross the wire.
        let [a, b] = self.diff;
        let [u, v, h] = self.slow;
        let q = r * (r - E::one());
        Quadratic {
            a: E::zero(),
            d: a + r * (b - a) + q * (self.fast[1] - self.fast[0]),
            k: u + r * (v - u) + q * h,
        }
    }
}

fn restore_pairs(words: &[u16], r: E, t: E, z: E) -> Vec<E> {
    let w = sc::equality(&[r, t]).into_iter().map(coordinates).collect::<Vec<_>>();
    // F0836. Keep the common shift outside both four-term dots.
    words
        .par_chunks_exact(8)
        .with_min_len(1024)
        .map(|p| {
            let mut a = [0_i128; 2];
            let mut b = [0_i128; 2];
            for (&weight, pair) in w.iter().zip(p.chunks_exact(2)) {
                accumulate(&mut a, weight, i64::from(pair[0]));
                accumulate(&mut b, weight, i64::from(pair[1]));
            }
            [z - finish_wide(a), z - finish_wide(b)]
        })
        .collect::<Vec<_>>()
        .into_flattened()
}

#[cfg(test)]
#[test]
fn product_leaf_messages() {
    // Compare with independent dense products at both endpoints and
    // the leading coefficient, including singular equality coordinates.
    let points = [
        E::zero(),
        E::one(),
        E::new(-F::one(), -F::from_u64(2)),
        E::new(F::from_u64(7), F::from_u64(11)),
    ];
    for bits in [0, 1, 8, 13] {
        let words = (0..(8usize << bits))
            .map(|j| {
                if j / 8 % 4 == 0 {
                    [65535, 0, 0, 65535, 0, 65535, 65535, 0][j % 8]
                } else {
                    ((j as u32).wrapping_mul(2654435761) >> 11) as u16
                }
            })
            .collect::<Vec<_>>();
        let suffix = (0..bits).map(|k| points[2 + k % 2]).collect::<Vec<_>>();
        let eq = sc::equality(&suffix);
        for (j, &r) in points.iter().enumerate() {
            let t = points[(j + 1) % 4];
            let z = points[(j + 2) % 4];
            let y = points[(j + 3) % 4];
            let grid = LeafGrid::new(&words, &suffix, z);
            let restored = restore_pairs(&words, r, t, z);
            let mut want = [E::zero(); 5];
            let lerp = |p: E, a: E, b: E| a + p * (b - a);
            for ((v, dst), &w) in words.as_chunks::<8>().0.iter().zip(restored.chunks_exact(2)).zip(&eq) {
                let [a, b, c, d, e, f, g, h] = v.map(|v| z - el(i64::from(v)));
                let (l, m, u, v) = (lerp(r, a, c), lerp(r, b, d), lerp(r, e, g), lerp(r, f, h));
                assert_eq!(dst, &[lerp(t, l, u), lerp(t, m, v)]);
                let terms = [
                    lerp(y, a * b, e * f),
                    lerp(y, c * d, g * h),
                    lerp(y, (c - a) * (d - b), (g - e) * (h - f)),
                    u * v - l * m,
                    (u - l) * (v - m),
                ];
                for (k, value) in want.iter_mut().zip(terms) {
                    *k += w * value
                }
            }
            let a = grid.first([want[0], want[1]], y);
            let b = grid.second(r);
            assert_eq!([a.a, a.a + a.d, a.k, b.d, b.k], want);
        }
    }
}
