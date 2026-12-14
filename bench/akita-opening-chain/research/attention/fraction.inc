// A level of the fractional sum is a table of (numerator, denominator).
#[derive(Clone, Copy, Debug)]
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
// A single head can fix the root numerator to zero. A collection of
// partial sums must bind both components before any reduction challenge.
fn fraction_tree(
    ch: &mut impl ProofChannel,
    leaf: Option<Vec<Frac>>,
    first: u32,
    depth_bits: usize,
    zero: bool,
    weighted: bool,
) -> Result<(Vec<E>, Frac, Frac)> {
    let prover = leaf.is_some();
    let mut levels = Vec::new();
    let mut root = [E::zero(); 2];
    if let Some(mut a) = leaf {
        if a.len() != 1 << depth_bits {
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
    let mut claim = start;
    let mut previous = [start; 2];
    let mut x: Vec<E> = vec![];
    for depth in 0..depth_bits {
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
            let msg = if prover {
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
                fold_tree(&mut v, |l, r| l.line(r, a));
                if !weighted {
                    prefix *= a * x[round] + (E::one() - a) * (E::one() - x[round]);
                }
            }
            y.push(a)
        }
        let mut pair = if prover {
            [v[0].0, v[0].1, v[1].0, v[1].1]
        } else {
            [E::zero(); 4]
        };
        exchange_extension_group::<F, E, _>(ch, site(stage, depth + 1), &mut pair)?;
        let left = Frac(pair[0], pair[1]);
        let right = Frac(pair[2], pair[3]);
        let weight = if weighted { E::one() } else { sc::product_point(&x, &y) };
        if sum != weight * left.merge(right).mix(rho) {
            return Err("fraction tree terminal".into());
        }
        let a = ext_challenge(ch, site(stage, depth + 2))?;
        previous = [left, right];
        claim = left.line(right, a);
        y.insert(0, a);
        x = y;
    }
    Ok((x, claim, start))
}

#[cfg(test)]
mod endpoint_tests {
    use super::*;

    fn e(i: usize) -> E {
        E::new(scalar(301 * i as i64 + 1), scalar(147 - (i * i) as i64))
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
