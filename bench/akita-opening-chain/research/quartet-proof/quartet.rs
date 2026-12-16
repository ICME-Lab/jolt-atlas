// I0466. Virtual keys are signed base values. The numerator stays in E.
fn mul_base(u: E, a: F) -> E {
    E::new(u.coeffs[0] * a, u.coeffs[1] * a)
}

#[derive(Clone, Copy)]
struct Pair {
    u: E,
    c: E,
    s: F,
    p: F,
}
impl Pair {
    fn new(x: &[Frac]) -> Self {
        let [Frac(u, a), Frac(v, b)] = [x[0], x[1]];
        assert_eq!([a.coeffs[1], b.coeffs[1]], [F::zero(); 2]);
        let (a, b) = (a.coeffs[0], b.coeffs[0]);
        Self {
            u: u + v,
            c: mul_base(u, b) + mul_base(v, a),
            s: a + b,
            p: a * b,
        }
    }
    fn at(self, z: E, zz: E) -> Frac {
        Frac(z * self.u + self.c, zz + mul_base(z, self.s) + ext(self.p))
    }
}

// In each group, quartet 0 and quartet 1 share the same suffix.
// High coefficients appear in the order N3,D3,N2,D2 per sibling.
fn moments(x: &[Pair], y: &[E]) -> [E; 8] {
    let inner = sc::equality(&y[..y.len().min(8)]);
    let outer = sc::equality(&y[y.len().min(8)..]);
    x.par_chunks(4 * inner.len())
        .enumerate()
        .map(|(i, block)| {
            let mut h = [E::zero(); 8];
            for (&w, g) in inner.iter().zip(block.chunks_exact(4)) {
                for (r, q) in h.chunks_exact_mut(4).zip(g.chunks_exact(2)) {
                    let (a, b) = (q[0], q[1]);
                    r[0] += w * (a.u + b.u);
                    r[1] += mul_base(w, a.s + b.s);
                    r[2] += w * (a.c + b.c + mul_base(a.u, b.s) + mul_base(b.u, a.s));
                    r[3] += mul_base(w, a.p + b.p + a.s * b.s);
                }
            }
            h.map(|v| v * outer[i])
        })
        .reduce(
            || [E::zero(); 8],
            |a, b| std::array::from_fn(|i| a[i] + b[i]),
        )
}

fn transfer_four(
    ch: &mut impl ProofChannel,
    stage: u32,
    y: &[E],
    t: E,
    rho: E,
    sum: E,
    z: [E; 2],
    pairs: &[Pair],
    v: &[Frac],
) -> Result<(E, [Frac; 2])> {
    let mut m = [E::zero(); 16];
    if !v.is_empty() {
        assert_eq!(v.len(), 4);
        for (w, f) in m.chunks_mut(2).zip(v) {
            w.copy_from_slice(&[f.0, f.1]);
        }
        m[8..].copy_from_slice(&moments(pairs, y));
    }
    let id = site(stage, y.len() + 1);
    exchange_extension_group::<F, E, _>(ch, id, &mut m)?;
    let eval = |j| Frac(m[j], m[j + 1]).merge(Frac(m[j + 2], m[j + 3]));
    if eval(0).line(eval(4), t).mix(rho) != sum {
        return Err("quartet parent".into());
    }
    let c = ext_challenge(ch, id)?;
    let l = (c - z[0]) * inv(z[1] - z[0])?;
    let read = |j: usize| {
        let k = 8 + 4 * (j / 2) + (j % 2);
        let high = |x: E| {
            let m4 = if j % 2 == 0 { E::zero() } else { x };
            ((m4 + m[k]) * x + m[k + 2]) * x * x
        };
        let a = m[j] - high(z[0]);
        let b = m[j + 4] - high(z[1]);
        high(c) + a + l * (b - a)
    };
    Ok((c, [Frac(read(0), read(1)), Frac(read(2), read(3))]))
}

fn paired(
    ch: &mut impl ProofChannel,
    start: u32,
    bits: usize,
    z: [E; 2],
    leaves: Option<Vec<Frac>>,
) -> Result<([E; 2], Vec<E>, Frac, E)> {
    pole_tree(
        ch,
        start,
        bits,
        z,
        leaves,
        std::env::var_os("AKITA_QUARTET").is_some(),
    )
}

fn pole_tree(
    ch: &mut impl ProofChannel,
    start: u32,
    bits: usize,
    z: [E; 2],
    leaves: Option<Vec<Frac>>,
    cut: bool,
) -> Result<([E; 2], Vec<E>, Frac, E)> {
    let prove = leaves.is_some();
    if cut {
        if z[0] == z[1] {
            return Err("repeated pole".into());
        }
        public_bytes(ch, site(start, 2), b"quartet/v1")?;
    }
    let zz = z.map(|a| a * a);
    let mut levels = vec![];
    let mut pads = vec![];
    let mut pairs = vec![];
    let mut roots = [E::zero(); 4];
    if let Some(v) = &leaves {
        let n = 1usize << bits;
        assert!(v.len() <= n && v.len() % 8 == 0);
        let (mut first, right): (Vec<_>, Vec<_>) = if cut {
            pairs = v
                .par_chunks_exact(2)
                .with_min_len(2048)
                .map(Pair::new)
                .collect();
            pairs
                .par_chunks_exact(2)
                .with_min_len(1024)
                .map(|w| {
                    let get = |i: usize| w[0].at(z[i], zz[i]).merge(w[1].at(z[i], zz[i]));
                    (get(0), get(1))
                })
                .unzip()
        } else {
            v.par_chunks_exact(2)
                .with_min_len(2048)
                .map(|w| {
                    let a = Pair::new(w);
                    (a.at(z[0], zz[0]), a.at(z[1], zz[1]))
                })
                .unzip()
        };
        first.extend(right);
        let tail = zz.map(|p| Frac(E::zero(), if cut { p * p } else { p }));
        let top = lift_layers(
            first,
            n >> usize::from(cut),
            tail,
            Frac::merge,
            &mut levels,
            &mut pads,
        );
        roots = [top[0].0, top[0].1, top[1].0, top[1].1];
    }
    exchange_extension_group::<F, E, _>(ch, site(start, 0), &mut roots)?;
    let values = [roots[0] * inv(roots[1])?, roots[2] * inv(roots[3])?];
    let prior = [Frac(roots[0], roots[1]), Frac(roots[2], roots[3])];
    let r = ext_challenge(ch, site(start, 1))?;
    let (mut x, mut claim, mut ends) = fraction_rounds(
        ch,
        start,
        bits - usize::from(cut),
        None,
        true,
        prove,
        levels,
        pads,
        vec![r],
        prior[0].line(prior[1], r),
        prior,
        |_, _| {},
        cut.then_some((z, &pairs)),
    )?;
    let mut pole = x.pop().unwrap();
    if !cut {
        let delta = z[1] - z[0];
        let shift = pole * (E::one() - pole) * delta * delta;
        claim.1 -= shift;
        for f in &mut ends {
            f.1 -= shift;
        }
        pole = z[0] + pole * delta;
    }
    let mut lower = vec![];
    let mut padding = vec![];
    if let Some(mut v) = leaves {
        v.par_iter_mut().for_each(|f| f.1 += pole);
        lower.push(v);
        padding.push((1, [Frac(E::zero(), pole); 2]));
        if cut {
            let square = pole * pole;
            lower.push(
                pairs
                    .par_iter()
                    .with_min_len(2048)
                    .map(|p| p.at(pole, square))
                    .collect(),
            );
            padding.push((1, [Frac(E::zero(), square); 2]));
        }
    }
    drop(pairs);
    let (point, out, _) = fraction_rounds(
        ch,
        start + 30,
        bits,
        None,
        true,
        prove,
        lower,
        padding,
        x,
        claim,
        ends,
        |_, _| {},
        None,
    )?;
    Ok((values, point, out, pole))
}

#[test]
fn quartet_check() -> Result<()> {
    let z = [E::new(scalar(5), scalar(17)), E::new(scalar(-7), scalar(3))];
    let b = 10;
    for n in [16, 528, 880, 1024] {
        let mut data = vec![Frac(E::zero(), E::zero()); 1 << b];
        for (i, f) in data.iter_mut().take(n - 3).enumerate() {
            let s = i as i64;
            *f = Frac(E::new(scalar(s - 300), scalar(s * s)), el(701 - 2 * s));
        }
        let mut size = 0;
        for cut in [false, true] {
            let mut author = new_prover_channel(TAG);
            let got = pole_tree(&mut author, 5, b, z, Some(data[..n].to_vec()), cut)?;
            let mut dense = new_prover_channel(TAG);
            pole_tree(&mut dense, 5, b, z, Some(data.clone()), cut)?;
            let wire = author.narg_string();
            assert_eq!(wire, dense.narg_string());
            let verify = |bytes: &[u8], mode| -> Result<()> {
                let mut ch = new_verifier_channel(TAG, bytes);
                let (s, x, w, p) = pole_tree(&mut ch, 5, b, z, None, mode)?;
                ch.check_eof()?;
                if (s, x.clone(), w, p) != got {
                    return Err("different transcript".into());
                }
                Ok(())
            };
            verify(wire, cut)?;
            let direct = z.map(|a| {
                data.iter()
                    .fold(E::zero(), |s, f| s + f.0 * inv(a + f.1).unwrap())
            });
            assert_eq!(got.0, direct);
            let weights = sc::equality(&got.1);
            let f = data
                .iter()
                .zip(weights)
                .fold(Frac(E::zero(), got.3), |p, (f, r)| {
                    Frac(p.0 + r * f.0, p.1 + r * f.1)
                });
            assert_eq!(got.2, f);
            if !cut {
                size = wire.len();
                continue;
            }
            assert_eq!(wire.len(), size + 8 * 16);
            assert!(verify(wire, false).is_err());
            for j in 0..16 {
                let mut altered = wire.to_vec();
                altered[(b * b - 6 + j) * 16] ^= 1;
                let mut ch = new_verifier_channel(TAG, &altered);
                assert!(pole_tree(&mut ch, 5, b, z, None, true).is_err());
            }
        }
    }
    assert!(pole_tree(&mut new_prover_channel(TAG), 5, b, [z[0]; 2], None, true).is_err());
    Ok(())
}
