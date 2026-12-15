// A level of the fractional sum is a table of (numerator, denominator).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Frac(E, E);
impl Frac {
    fn merge(self, b: Self) -> Self {
        Self(self.0 * b.1 + self.1 * b.0, self.1 * b.1)
    }
    fn line(self, b: Self, r: E) -> Self {
        Self(self.0 + r * (b.0 - self.0), self.1 + r * (b.1 - self.1))
    }
    fn mix(self, r: E) -> E {
        self.0 + r * self.1
    }
}
// The final layer can use key projections directly. Supply the same
// curvature and the same interleaved fold as the literal fraction leaves.
trait FractionPairs: Sync {
    fn at(&self, k: usize) -> [Frac; 2];
    fn leading(&self, suffix: &[E], rho: E) -> E;
    fn folded(&self, pairs: usize, alpha: E) -> Vec<Frac>;
}

#[cfg(test)]
impl<T: Fn(usize) -> [Frac; 2] + Sync> FractionPairs for T {
    fn at(&self, k: usize) -> [Frac; 2] {
        self(k)
    }
    fn leading(&self, suffix: &[E], rho: E) -> E {
        let delta = |a: Frac, b: Frac| Frac(b.0 - a.0, b.1 - a.1);
        sc::equality(suffix)
            .into_iter()
            .enumerate()
            .fold(E::zero(), |s, (i, w)| {
                let [a, b] = self(2 * i);
                let [c, d] = self(2 * i + 1);
                s + w * delta(a, c).merge(delta(b, d)).mix(rho)
            })
    }
    fn folded(&self, pairs: usize, alpha: E) -> Vec<Frac> {
        (0..pairs)
            .flat_map(|i| {
                let [a, b] = self(2 * i);
                let [c, d] = self(2 * i + 1);
                [a.line(c, alpha), b.line(d, alpha)]
            })
            .collect()
    }
}

// A single head can fix the root numerator to zero. A collection of
// partial sums must bind both components before any reduction challenge.
fn fraction_tree(
    ch: &mut impl ProofChannel,
    leaf: Option<Vec<Frac>>,
    source: Option<&dyn FractionPairs>,
    first: u32,
    depth_bits: usize,
    zero: bool,
    weighted: bool,
) -> Result<(Vec<E>, Frac, Frac, [Frac; 2])> {
    if depth_bits < 2 || (source.is_some() && leaf.is_some()) {
        return Err("bad fraction source".into());
    }
    let prover = leaf.is_some() || source.is_some();
    let mut levels = Vec::new();
    let mut root = [E::zero(); 2];
    // Pair the two layers before storing any values. Only their parents
    // and higher levels need to survive the top-down reductions.
    let base = source.map(|at| {
        (0..1usize << (depth_bits - 1))
            .into_par_iter()
            .with_min_len(1024)
            .map(|i| {
                let [a, b] = at.at(i);
                a.merge(b)
            })
            .collect::<Vec<_>>()
    });
    if let Some(mut a) = base.or(leaf) {
        if a.len() != 1 << (depth_bits - usize::from(source.is_some())) {
            return Err("bad tree size".into());
        }
        while a.len() > 1 {
            let v = a.par_chunks_exact(2).map(|w| w[0].merge(w[1])).collect();
            levels.push(a);
            a = v;
        }
        if zero && a[0].0 != E::zero() {
            return Err("nonzero logarithmic sum".into());
        }
        root = [a[0].0, a[0].1];
    }
    exchange_extension_group::<F, E, _>(ch, site(first, 0), &mut root[usize::from(zero)..])?;
    if root[1] == E::zero() {
        return Err("zero denominator".into());
    }
    let start = Frac(root[0], root[1]);
    let (x, claim, previous) = fraction_rounds(
        ch,
        first,
        depth_bits,
        source,
        weighted,
        prover,
        levels,
        vec![],
        start,
        [start; 2],
        |_, _| {},
    )?;
    Ok((x, claim, start, previous))
}

// At a nonzero gate send both denominators and the numerator that
// multiplies the other denominator. A zero gate has the original width.
fn fraction_edge(
    ch: &mut impl ProofChannel,
    stage: u32,
    j: usize,
    mode: Edge,
    parent: E,
    rho: E,
    values: Option<[Frac; 2]>,
) -> Result<[Frac; 2]> {
    let [a, b] = values.unwrap_or([Frac(E::zero(), E::zero()); 2]);
    if mode != Edge::Reduced || parent == E::zero() {
        let mut pair = [a.0, a.1, b.0, b.1];
        exchange_extension_group::<F, E, _>(ch, site(stage, j), &mut pair)?;
        return Ok([Frac(pair[0], pair[1]), Frac(pair[2], pair[3])]);
    }
    let mut fields = [a.1, b.1, if b.1 == E::zero() { a.0 } else { b.0 }];
    exchange_extension_group::<F, E, _>(ch, site(stage, j), &mut fields)?;
    if let Some(pair) = values {
        return Ok(pair);
    }
    let [d, w, c] = fields;
    let solve = |x: E, y: E| -> Result<E> {
        let inv = jolt_field::Field::inverse(&y).ok_or("two zero fraction pivots")?;
        Ok((parent - x * (c + rho * y)) * inv)
    };
    if w == E::zero() {
        Ok([Frac(c, d), Frac(solve(w, d)?, w)])
    } else {
        Ok([Frac(solve(d, w)?, d), Frac(c, w)])
    }
}

#[test]
fn fraction_edge_decoding() -> Result<()> {
    let tag = b"interior/fraction/read";
    let rho = E::new(scalar(2), scalar(3));
    for d in 0..3 {
        for w in 0..3 {
            let pair = [Frac(el(3), el(d)), Frac(el(11), el(w))];
            let p = pair[0].merge(pair[1]).mix(rho);
            for mode in [Edge::Line, Edge::Direct, Edge::Reduced] {
                let mut writer = new_prover_channel(tag);
                assert_eq!(fraction_edge(&mut writer, 6, 2, mode, p, rho, Some(pair))?, pair);
                let bytes = writer.narg_string();
                assert_eq!(bytes.len(), if mode == Edge::Reduced && p != E::zero() { 48 } else { 64 });
                let mut reader = new_verifier_channel(tag, bytes);
                assert_eq!(fraction_edge(&mut reader, 6, 2, mode, p, rho, None)?, pair);
                reader.check_eof()?;
            }
        }
    }
    let mut r = new_verifier_channel(tag, &[0; 48]);
    assert!(fraction_edge(&mut r, 6, 2, Edge::Reduced, E::one(), rho, None).is_err());
    Ok(())
}

// The starting point can be empty or a verified boundary inside the tree.
fn fraction_rounds(
    ch: &mut impl ProofChannel,
    first: u32,
    depth_bits: usize,
    source: Option<&dyn FractionPairs>,
    weighted: bool,
    prover: bool,
    mut levels: Vec<Vec<Frac>>,
    mut x: Vec<E>,
    mut claim: Frac,
    mut previous: [Frac; 2],
    mut tap: impl FnMut(usize, &[Frac]),
) -> Result<(Vec<E>, Frac, [Frac; 2])> {
    let edges = Edge::selected();
    for depth in x.len()..depth_bits {
        let stage = first + 1 + depth as u32;
        let rho = ext_challenge(ch, site(stage, 0))?;
        let mut sum = claim.mix(rho);
        let mut v = levels.pop().unwrap_or_default();
        let mut prefix = E::one();
        let mut y = Vec::new();
        let project = |a: Frac, b: Frac| a.0 * b.1 + a.1 * (b.0 + rho * b.1);
        let delta = |a: Frac, b: Frac| Frac(b.0 - a.0, b.1 - a.1);
        for round in 0..depth {
            let prior = (round == 0).then(|| previous.map(|p| p.mix(rho)));
            let implicit = source.filter(|_| round == 0 && depth + 1 == depth_bits);
            let msg = if let Some(at) = implicit {
                let [a, b] = previous.map(|v| v.mix(rho));
                Quadratic {
                    a,
                    d: b - a,
                    k: at.leading(&x[1..], rho),
                }
            } else if prover {
                tree_message(
                    &v,
                    &x[round..],
                    prefix,
                    sum,
                    prior,
                    |a, b| project(*a, *b),
                    |d| project(delta(d[0], d[2]), delta(d[1], d[3])),
                )
            } else {
                Quadratic::empty()
            };
            let a = msg.round(ch, stage, round + 1, weighted, x[round], prior, &mut sum)?;
            if prover {
                if let Some(at) = implicit {
                    v = at.folded(1 << (depth_bits - 2), a);
                } else {
                    fold_tree(&mut v, |l, r| l.line(r, a));
                }
                if depth + 1 == depth_bits {
                    tap(round + 1, &v);
                }
                if !weighted {
                    prefix *= a * x[round] + (E::one() - a) * (E::one() - x[round]);
                }
            }
            y.push(a)
        }
        let mode = edges.interior(weighted, depth + 1 == depth_bits);
        let [left, right] = fraction_edge(ch, stage, depth + 1, mode, sum, rho, prover.then(|| [v[0], v[1]]))?;
        let weight = if weighted { E::one() } else { sc::product_point(&x, &y) };
        if sum != weight * left.merge(right).mix(rho) {
            return Err("fraction tree terminal".into());
        }
        let a = mode.coordinate(ch, stage, depth + 2)?;
        previous = [left, right];
        claim = left.line(right, a);
        y.insert(0, a);
        x = y;
    }
    Ok((x, claim, previous))
}

#[cfg(test)]
mod endpoint_tests {
    use super::*;

    fn e(i: usize) -> E {
        E::new(scalar(301 * i as i64 + 1), scalar(147 - (i * i) as i64))
    }

    #[test]
    fn paired_fraction_reads() {
        let tag = b"paired/fractions/check";
        for bits in 2..=14 {
            let at = |i: usize| [Frac(e(4 * i + 1), e(4 * i + 2)), Frac(e(4 * i + 3), e(4 * i + 4))];
            let n = 1usize << (bits - 1);
            let full = (0..n).flat_map(at).collect::<Vec<_>>();
            let unit = Frac(E::zero(), E::one());
            let root = |lane| (0..n).fold(unit, |v, i| v.merge(at(i)[lane]));
            let merged = root(0usize).merge(root(1usize));
            for weighted in [false, true] {
                let mut direct = new_prover_channel(tag);
                let reference = fraction_tree(&mut direct, Some(full.clone()), None, 5, bits, false, weighted).unwrap();
                let mut lazy = new_prover_channel(tag);
                let actual = fraction_tree(&mut lazy, None, Some(&at), 5, bits, false, weighted).unwrap();
                assert_eq!(reference, actual);
                let bytes = lazy.narg_string();
                assert_eq!(bytes, direct.narg_string());
                let mut read = new_verifier_channel(tag, bytes);
                assert_eq!(
                    fraction_tree(&mut read, None, None, 5, bits, false, weighted).unwrap(),
                    actual
                );
                read.check_eof().unwrap();
                let (x, leaf, r, pair) = actual;
                assert_eq!(r, merged);
                let w = sc::equality(&x[1..]);
                for j in 0..2 {
                    let (mut a, mut b) = (E::zero(), E::zero());
                    for (i, &v) in w.iter().enumerate() {
                        let u = at(i)[j];
                        a += v * u.0;
                        b += v * u.1;
                    }
                    assert_eq!(pair[j], Frac(a, b));
                }
                assert_eq!(leaf, pair[0].line(pair[1], x[0]));
            }
        }
    }

    #[test]
    fn endpoints_and_singular_coordinates() {
        for log in [1, 7, 10, 13, 14] {
            let mut x = (1..=log).map(e).collect::<Vec<_>>();
            let w = sc::equality(&x[1..]);
            let q = (0..4 * w.len())
                .map(|j| Frac(e(2 * j + 10), e(2 * j + 11)))
                .collect::<Vec<_>>();
            let rho = e(333);
            let dense = |t| {
                q.chunks_exact(4).zip(&w).fold(E::zero(), |s, (v, &a)| {
                    s + a * v[0].line(v[2], t).merge(v[1].line(v[3], t)).mix(rho)
                })
            };
            let y = [0, 1, 2, 3].map(|i| dense(el(i)));
            for (u, prefix) in [
                (E::zero(), e(42)),
                (E::one(), e(43)),
                (e(67), E::zero()),
                (e(69), e(71)),
                (E::zero(), E::one()),
                (E::one(), E::one()),
                (e(81), E::one()),
            ] {
                x[0] = u;
                let z = [0, 1, 2, 3].map(|k| {
                    let t = el(k as i64);
                    prefix * ((E::one() - u) * (E::one() - t) + u * t) * y[k]
                });
                for prior in [None, Some([y[0], y[1]])] {
                    let diff = |a: Frac, b: Frac| Frac(b.0 - a.0, b.1 - a.1);
                    let got = tree_message(
                        &q,
                        &x,
                        prefix,
                        z[0] + z[1],
                        prior,
                        |a, b| a.merge(*b).mix(rho),
                        |d| diff(d[0], d[2]).merge(diff(d[1], d[3])).mix(rho),
                    );
                    assert_eq!(got.cubic(u), [z[0], z[2], z[3]]);
                    if prefix == E::one() {
                        let tag = b"tree/weighted/check";
                        let mut ch = new_prover_channel(tag);
                        let mut claim = z[0] + z[1];
                        let t = got.round(&mut ch, 1, 0, true, u, prior, &mut claim).unwrap();
                        assert_eq!(claim, dense(t));
                        let bytes = ch.narg_string();
                        assert_eq!(bytes.len(), if prior.is_some() { 16 } else { 32 });
                        let mut reader = new_verifier_channel(tag, bytes);
                        let mut read = z[0] + z[1];
                        let a = Quadratic::empty()
                            .round(&mut reader, 1, 0, true, u, prior, &mut read)
                            .unwrap();
                        reader.check_eof().unwrap();
                        assert_eq!((a, read), (t, claim));
                        if prior.is_some() {
                            let mut bad = z[0] + z[1] + E::one();
                            assert!(got.round(&mut ch, 1, 0, true, u, prior, &mut bad).is_err());
                        }
                    }
                }
            }
        }
    }
}
