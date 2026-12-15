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

    // F0980-F0982. The high factors are those of the current parent.
    // A block's shift enters the two slopes before aggregation.
    fn across(words: &[u16], suffix: &[E], shifts: &[E]) -> Self {
        if shifts.len() == 1 {
            return Self::new(words, suffix, shifts[0]);
        }
        let (low, high) = suffix.split_at(suffix.len() - shifts.len().ilog2() as usize);
        let mut out = Self {
            fast: [E::zero(); 2],
            diff: [E::zero(); 2],
            slow: [E::zero(); 3],
        };
        for ((chunk, &z), w) in words.chunks_exact(8 << low.len()).zip(shifts).zip(sc::equality(high)) {
            let local = Self::new(chunk, low, z);
            for (dst, v) in out
                .fast
                .iter_mut()
                .chain(&mut out.diff)
                .chain(&mut out.slow)
                .zip(local.fast.into_iter().chain(local.diff).chain(local.slow))
            {
                *dst += w * v;
            }
        }
        out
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

fn restore_pairs(words: &[u16], r: E, t: E, shifts: &[E]) -> Vec<E> {
    let bits = (words.len() / 8 / shifts.len()).ilog2();
    let w = sc::equality(&[r, t]).into_iter().map(coordinates).collect::<Vec<_>>();
    // F0836. Keep the common shift outside both four-term dots.
    words
        .par_chunks_exact(8)
        .with_min_len(1024)
        .enumerate()
        .map(|(i, p)| {
            let z = shifts[i >> bits];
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
            let restored = restore_pairs(&words, r, t, &[z]);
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

// I0178. One block contains an integral number of eight-word chunks.
// The first two endpoints come from the preceding tree level. Do not
// round, divide, or combine shifts across blocks before taking slopes.
#[inline]
fn shifted_pair(p: &[u16], z: E, zz: E) -> E {
    let (u, v) = (i64::from(p[0]), i64::from(p[1]));
    zz - z * el(u + v) + el(u * v)
}

#[inline]
fn pair_delta(p: &[u16], z: E) -> E {
    let (a, b) = (i64::from(p[0]), i64::from(p[1]));
    let (c, d) = (i64::from(p[4]), i64::from(p[5]));
    el(c * d - a * b) - z * el((c + d) - (a + b))
}

fn quad_products(words: &[u16], shifts: &[E]) -> Vec<E> {
    let bits = (words.len() / 4 / shifts.len()).ilog2();
    let squares: Vec<_> = shifts.iter().map(|&z| (z, z * z)).collect();
    words
        .par_chunks_exact(4)
        .with_min_len(1024)
        .enumerate()
        .map(|(i, p)| {
            let (z, zz) = squares[i >> bits];
            shifted_pair(p, z, zz) * shifted_pair(&p[2..], z, zz)
        })
        .collect()
}
fn upper_tree(words: &[u16], shifts: &[E]) -> (Vec<Vec<E>>, E) {
    let (mut levels, root) = tree(quad_products(words, shifts));
    // Preserve the depth numbering used to select the roots.
    levels.insert(0, Vec::new());
    (levels, root)
}

fn resume_products(
    ch: &mut impl ProofChannel,
    stage: u32,
    words: &[u16],
    shifts: &[E],
    x: &[E],
    last: [E; 2],
    parent: &mut E,
) -> Result<(E, Vec<E>)> {
    let begin = Instant::now();
    let bits = (words.len() / 8 / shifts.len()).ilog2();
    debug_assert_eq!(words.len(), 4 << x.len());
    let msg = tree_coeffs(x, E::one(), *parent, Some(last), |i| {
        let p = &words[i * 8..][..8];
        let z = shifts[i >> bits];
        [E::zero(), pair_delta(p, z) * pair_delta(&p[2..], z)]
    });
    let r = msg.round(ch, stage, 0, true, x[0], Some(last), parent)?;
    let mid = begin.elapsed().as_nanos();
    let squares: Vec<_> = shifts.iter().map(|&z| (z, z * z)).collect();
    let v = words
        .par_chunks_exact(8)
        .with_min_len(1024)
        .enumerate()
        .map(|(i, p)| {
            let (z, zz) = squares[i >> bits];
            let fold = |q: &[u16]| shifted_pair(q, z, zz) + r * pair_delta(q, z);
            [fold(p), fold(&p[2..])]
        })
        .collect::<Vec<_>>()
        .into_flattened();
    if std::env::var_os("AKITA_PHASES").is_some() {
        eprintln!(
            "resume pairs {} message {} fold {}",
            words.len(),
            mid,
            begin.elapsed().as_nanos() - mid
        );
        columns::footprint("range_resume", words.len().ilog2() as usize);
    }
    Ok((r, v))
}
