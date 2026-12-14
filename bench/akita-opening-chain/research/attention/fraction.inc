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
    let mut x: Vec<E> = vec![];
    for depth in 0..depth_bits {
        let stage = first + 1 + depth as u32;
        let rho = ext_challenge(ch, site(stage, 0))?;
        let mut sum = claim.mix(rho);
        let mut v = levels.pop().unwrap_or_default();
        let mut eq = if prover { sc::equality(&x) } else { vec![] };
        let mut y = Vec::new();
        for round in 0..depth {
            let mut msg = [E::zero(); 3];
            if prover {
                msg = v
                    .par_chunks_exact(4)
                    .zip(eq.par_chunks_exact(2))
                    .fold(
                        || [E::zero(); 3],
                        |mut a, (s, b)| {
                            let (mut l, mut r, mut e) = (s[0], s[1], b[0]);
                            let delta = |l: Frac, r: Frac| Frac(r.0 - l.0, r.1 - l.1);
                            let (dl, dr, de) = (delta(l, s[2]), delta(r, s[3]), b[1] - b[0]);
                            for u in 0..=3 {
                                if u != 1 {
                                    a[if u == 0 { 0 } else { u - 1 }] += e * l.merge(r).mix(rho);
                                }
                                l = Frac(l.0 + dl.0, l.1 + dl.1);
                                r = Frac(r.0 + dr.0, r.1 + dr.1);
                                e += de;
                            }
                            a
                        },
                    )
                    .reduce(|| [E::zero(); 3], |a, b| std::array::from_fn(|t| a[t] + b[t]))
            }
            let a = sc::round(ch, stage, round + 1, &mut msg, &mut sum)?;
            if prover {
                let n = v.len() / 2;
                for i in 0..n / 2 {
                    v[2 * i] = v[4 * i].line(v[4 * i + 2], a);
                    v[2 * i + 1] = v[4 * i + 1].line(v[4 * i + 3], a);
                }
                v.truncate(n);
                fold(&mut eq, a);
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
        if sum != sc::product_point(&x, &y) * left.merge(right).mix(rho) {
            return Err("fraction tree terminal".into());
        }
        let a = ext_challenge(ch, site(stage, depth + 2))?;
        claim = left.line(right, a);
        y.insert(0, a);
        x = y;
    }
    Ok((x, claim, start))
}
