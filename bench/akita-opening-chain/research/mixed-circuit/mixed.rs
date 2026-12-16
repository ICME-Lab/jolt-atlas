// I0437, I0440. Only the honest producer uses the small alphabet.
use std::sync::OnceLock;
static POLICY: OnceLock<usize> = OnceLock::new();
type Atom = (E, u32);

fn fill(n: usize, mut x: E, mut d: E, slope: E) -> Vec<E> {
    (0..n)
        .map(|_| {
            let v = x;
            x += d;
            d += slope;
            v
        })
        .collect()
}
fn stride(mut x: E) -> E {
    for _ in 0..9 {
        x += x;
    }
    x
}

struct Poles {
    a: E,
    b: E,
    c: E,
    mode: usize,
    den: Vec<E>,
}
impl Poles {
    fn new([a, b, c]: [E; 3], mode: usize) -> Self {
        let mut den = if mode == 0 {
            vec![]
        } else {
            fill(
                if mode == 1 { B } else { 512 },
                a * b,
                E::one() - a - b,
                el(2),
            )
        };
        if mode == 2 {
            den.extend(fill(
                256,
                E::zero(),
                el(1 << 18) - stride(a + b),
                el(1 << 19),
            ));
        }
        Self { a, b, c, mode, den }
    }
    fn offset(&self, rho: E) -> Vec<E> {
        if self.mode == 0 {
            return vec![];
        }
        let mut v = fill(
            if self.mode == 1 { B } else { 512 },
            rho * (self.a + self.b - self.c),
            -rho,
            E::zero(),
        );
        if self.mode == 2 {
            v.extend(fill(256, E::zero(), -stride(rho), E::zero()));
        }
        v
    }
    fn fraction(&self, (w, g): Atom) -> Frac {
        let x = el(g.into());
        let d = match self.mode {
            0 => (self.a - x) * (self.b - x),
            1 => self.den[g as usize],
            _ => {
                let (l, h) = (g & 511, g >> 9);
                self.den[l as usize] + self.den[512 + h as usize] + el(((l * h) << 10).into())
            }
        };
        Frac((self.c - x) * w, d)
    }
    fn pair(&self, (w, g): Atom, rho: E, off: &[E]) -> [E; 2] {
        let x = el(g.into());
        let bias = match self.mode {
            0 => rho * (self.a + self.b - self.c - x),
            1 => off[g as usize],
            _ => off[(g & 511) as usize] + off[512 + (g >> 9) as usize],
        };
        [self.c - x, w + bias]
    }
}

fn mixed(
    ch: &mut impl ProofChannel,
    start: u32,
    bits: usize,
    p: &Poles,
    leaves: Option<Vec<Atom>>,
) -> Result<(E, Vec<E>, Frac)> {
    let prove = leaves.is_some();
    let mut levels = vec![];
    let mut roots = [E::zero(); 4];
    if let Some(v) = &leaves {
        if bits < 2 || v.len() != 1 << bits {
            return Err("mixed size".into());
        }
        let mut layer = v
            .par_iter()
            .with_min_len(4096)
            .map(|&a| p.fraction(a))
            .collect::<Vec<_>>();
        while layer.len() > 2 {
            let next = layer
                .par_chunks_exact(2)
                .with_min_len(2048)
                .map(|s| s[0].merge(s[1]))
                .collect();
            levels.push(layer);
            layer = next;
        }
        roots = [layer[0].0, layer[0].1, layer[1].0, layer[1].1];
    }
    exchange_extension_group::<F, E, _>(ch, site(start, 0), &mut roots)?;
    let kids = [Frac(roots[0], roots[1]), Frac(roots[2], roots[3])];
    let root = kids[0].merge(kids[1]);
    let value = root.0 * inv(root.1)?;
    let t = ext_challenge(ch, site(start, 1))?;
    let (x, claim, prior) = fraction_rounds(
        ch,
        start,
        bits,
        None,
        true,
        prove,
        levels,
        vec![t],
        kids[0].line(kids[1], t),
        kids,
        |_, _| {},
    )?;
    let stage = start + 30;
    let rho = ext_challenge(ch, site(stage, 0))?;
    let correction = rho * (p.a - p.c) * (p.b - p.c);
    let mut sum = claim.mix(rho) - correction;
    let old = prior.map(|s| s.mix(rho) - correction);
    let mut pairs = leaves
        .map(|v| {
            let off = p.offset(rho);
            v.par_iter()
                .with_min_len(4096)
                .map(|&a| p.pair(a, rho, &off))
                .collect::<Vec<_>>()
                .into_flattened()
        })
        .unwrap_or_default();
    let mut r = Vec::with_capacity(bits);
    for j in 0..bits {
        let ends = (j == 0).then_some(old);
        let q = if prove {
            tree_message(
                &pairs,
                &x[j..],
                E::one(),
                sum,
                ends,
                |a, b| *a * *b,
                |v| (v[2] - v[0]) * (v[3] - v[1]),
            )
        } else {
            Quadratic::empty()
        };
        let u = q.round(ch, stage, j + 1, true, x[j], ends, &mut sum)?;
        if prove {
            fold_tree(&mut pairs, |a, b| a + u * (b - a));
        }
        r.push(u);
    }
    let mut lr = if prove {
        [pairs[0], pairs[1]]
    } else {
        [E::zero(); 2]
    };
    exchange_extension_group::<F, E, _>(ch, site(stage, bits + 1), &mut lr)?;
    if sum != lr[0] * lr[1] {
        return Err("mixed product".into());
    }
    let g = p.c - lr[0];
    Ok((value, r, Frac(lr[1] - rho * (p.a + p.b - p.c - g), -g)))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn u(i: i64) -> E {
        E::new(scalar(i + 5), scalar(3 * i - 7))
    }

    #[test]
    fn every_key() {
        let z = [u(5), u(10), u(13)];
        let refp = Poles::new(z, 0);
        for mode in 1..3 {
            let p = Poles::new(z, mode);
            let rho = u(1);
            let off = p.offset(rho);
            for g in 0..B {
                let a = (u(8), g as u32);
                assert_eq!(p.fraction(a), refp.fraction(a));
                assert_eq!(p.pair(a, rho, &off), refp.pair(a, rho, &[]));
            }
        }
    }

    #[test]
    fn both_and_null() -> Result<()> {
        for bits in [2, 3, 6, 10, 14] {
            let v = (0..1 << bits)
                .map(|i| {
                    if i % 5 == 0 {
                        (E::zero(), 0)
                    } else {
                        (u(i), ((i * 17373 + 311) as u32) & 131071)
                    }
                })
                .collect::<Vec<_>>();
            for b in [u(0), u(3)] {
                let a = u(0);
                let c = a + u(9) * (b - a);
                let z = [a, b, c];
                let mut copy = vec![];
                for mode in 0..3 {
                    let p = Poles::new(z, mode);
                    let mut w = new_prover_channel(TAG);
                    let data = mixed(&mut w, 5, bits, &p, Some(v.clone()))?;
                    if mode == 0 {
                        copy = w.narg_string().to_vec();
                    }
                    assert_eq!(w.narg_string(), copy.as_slice());
                    assert_eq!(copy.len(), 16 * (bits * bits + 4 * bits + 2));
                    let mut read = new_verifier_channel(TAG, &copy);
                    assert_eq!(mixed(&mut read, 5, bits, &Poles::new(z, 0), None)?, data);
                    read.check_eof()?;
                    let (total, r, f) = data;
                    let mut target = E::zero();
                    let mut atom = Frac(E::zero(), E::zero());
                    for (&(mu, g), q) in v.iter().zip(sc::equality(&r)) {
                        let x = el(g.into());
                        target += mu * (u(9) * inv(a - x)? + (E::one() - u(9)) * inv(b - x)?);
                        atom.0 += mu * q;
                        atom.1 -= x * q;
                    }
                    assert_eq!(total, target);
                    assert_eq!(f, atom);
                }
            }
        }
        Ok(())
    }
}
