// One double-pole product per layer over all padded Down remainders.
// Every padded output has two deterministic zero words.
struct Direction {
    low: Vec<E>,
    high: Vec<E>,
    channel: Vec<E>,
    down: Vec<E>,
}
fn inner(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(E::zero(), |v, (&x, &y)| v + x * y)
}
fn sum(a: &[E]) -> E {
    a.iter().copied().fold(E::zero(), |v, w| v + w)
}
fn times(w: &[E], row: &[i16]) -> E {
    assert_eq!(w.len(), row.len());
    w.iter()
        .zip(row)
        .fold(E::zero(), |s, (&a, &b)| s + scale(a, b.into()))
}
fn directions(
    ch: &mut impl ProofChannel,
    p: &Public,
    side: &[u8],
    early: &[u8],
    alpha: &Alphabet,
    witness: Option<&Witness>,
) -> Result<(Vec<Direction>, E, E)> {
    let c = p.c;
    public_bytes(ch, site(0, 0), &digest(&[TAG, &p.id, side, early]))?;
    let z = ext_challenges::<E, _>(ch, site(1, 0), 2)?;
    let z = [z[0], z[1]];
    let mut expected = [E::one(); 2];
    for (i, &cnt) in alpha.counts.iter().enumerate() {
        for k in 0..2 {
            let b = z[k] - el(i as i64);
            if b == E::zero() {
                return Err("range pole".into());
            }
            expected[k] *= power(b, cnt);
        }
    }
    let mut actual = [E::one(); 2];
    let mut endpoints = Vec::new();
    for l in 0..L {
        let words = witness.map(|w| w.parts[l].words.as_slice());
        let (roots, point) = product(ch, 5 + 30 * l as u32, c.e() - 4, z, words)?;
        for k in 0..2 {
            actual[k] *= roots[k]
        }
        endpoints.push(point);
    }
    if actual != expected {
        return Err("range comparison".into());
    }
    let lambda = ext_challenges::<E, _>(ch, site(1000, 0), L)?;
    let mask = ext_challenge(ch, site(1000, 1))?;
    if mask == E::zero() {
        return Err("zero mask".into());
    }
    let list = endpoints
        .into_par_iter()
        .enumerate()
        .map(|(l, (x, v))| {
            let channel = sc::equality(&x[1..11]);
            let time = sc::equality(&x[11..]);
            let a = lambda[l] * (E::one() - x[0]);
            let b = lambda[l] * x[0] - scale(a, 65536);
            let low = time[..c.t].iter().map(|&w| w * a).collect::<Vec<_>>();
            let high = time[..c.t].iter().map(|&w| w * b).collect::<Vec<_>>();
            let mut y = lambda[l] * v - scale(sum(&high), BIAS);
            for (&w, row) in low.iter().zip(p.y[l * c.t * D..].chunks_exact(D)) {
                let r = row.iter().zip(&channel).fold(E::zero(), |z, (&o, &beta)| {
                    z + scale(beta, S * i64::from(o) - S / 2)
                });
                y += w * r;
            }
            let mut down = vec![E::zero(); J];
            for (&b, d) in channel.iter().zip(p.d[l * J * D..].chunks_exact(J)) {
                for (y, &w) in down.iter_mut().zip(d) {
                    *y += scale(b, w.into())
                }
            }
            (
                Direction {
                    low,
                    high,
                    channel,
                    down,
                },
                y,
            )
        })
        .collect::<Vec<_>>();
    let mut goal = scale(mask, alpha.sum);
    let mut dir = Vec::with_capacity(L);
    for (w, v) in list {
        goal += v;
        dir.push(w)
    }
    if c.control {
        // A' = A-1. The contribution of 1 is itself a virtual Up read.
        goal -= (0..L)
            .into_par_iter()
            .map(|l| {
                let w = &dir[l];
                let h = contract_x(p, l, &w.low);
                projected(&h, &p.pu[l * D..][..D], &p.u[l * J * D..][..J * D], &w.down)
            })
            .reduce(E::zero, |x, y| x + y);
    }
    Ok((dir, mask, goal))
}
// F3023. Both the row and feature directions are multiplied at the
// Boolean grid before evaluating a linear projection.
fn contract_x(p: &Public, l: usize, time: &[E]) -> Vec<E> {
    let mut a = vec![E::zero(); D];
    for (&w, row) in time.iter().zip(p.x[l * p.c.t * D..].chunks_exact(D)) {
        for (x, &v) in a.iter_mut().zip(row) {
            *x += scale(w, v.into())
        }
    }
    a
}
fn projected(h: &[E], post: &[i32], w: &[i16], v: &[E]) -> E {
    let scaled = h
        .iter()
        .zip(post)
        .map(|(&x, &b)| scale(x, 1i64 << b))
        .collect::<Vec<_>>();
    w.chunks_exact(D)
        .zip(v)
        .fold(E::zero(), |s, (row, &a)| s + a * times(&scaled, row))
}
fn hadamard(a: &[E], b: &[E]) -> Vec<E> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).collect()
}
fn up_read(p: &Public, l: usize, j: usize, h: &[E], b: &[E]) -> E {
    let offset = (l * J + j * D) * D;
    projected(h, &p.pu[l * D..][..D], &p.u[offset..][..D * D], b)
}
fn address(p: &Public, l: usize, j: usize, h: &[E], b: &[E]) -> E {
    let offset = (l * J + j * D) * D;
    projected(h, &p.pg[l * D..][..D], &p.g[offset..][..D * D], b)
}
fn weight(w: &Direction, i: usize, j: usize, u: i64) -> E {
    w.low[i] * scale(w.down[j], u)
}

fn histogram(p: &Public, alpha: &Alphabet, w: &Witness, d: &[Direction], r: E) -> Vec<E> {
    let c = p.c;
    if c.control {
        let mut a = vec![0u32; c.m()];
        for part in &w.parts {
            for &g in &part.g {
                a[alpha.slot(c, g)] += 1
            }
        }
        return a.into_iter().map(|v| el(v.into())).collect();
    }
    (0..4usize)
        .into_par_iter()
        .map(|k| {
            let mut a = vec![E::zero(); c.m()];
            for l in (k..L).step_by(4) {
                let part = &w.parts[l];
                for (i, (&g, &u)) in part.g.iter().zip(&part.u).enumerate() {
                    a[alpha.slot(c, g)] += weight(&d[l], i / J, i % J, u) + r;
                }
            }
            a
        })
        .reduce_with(|mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        })
        .unwrap()
}
struct End {
    time: Vec<E>,
    feat: Vec<E>,
    implied: E,
}
fn frac_block(p: &Public, j: usize, part: &Part, w: &Direction, r: E) -> Vec<Frac> {
    let c = p.c;
    let mut list = vec![Frac(E::zero(), E::zero()); c.n()];
    list[..D * c.t]
        .par_chunks_mut(D)
        .enumerate()
        .for_each(|(i, row)| {
            for (b, y) in row.iter_mut().enumerate() {
                let k = i * J + j * D + b;
                let g = part.g[k];
                *y = if c.control {
                    Frac(
                        E::one(),
                        -el(g.into()) - scale(r, label(&p.labels, g).into()),
                    )
                } else {
                    Frac(weight(w, i, j * D + b, part.u[k]) + r, -el(g.into()))
                };
            }
        });
    list
}
fn endpoint(
    p: &Public,
    w: &Direction,
    l: usize,
    j: usize,
    x: &[E],
    pole: E,
    result: Frac,
    r: E,
    witness: Option<&Witness>,
) -> Result<End> {
    let c = p.c;
    let feat = sc::equality(&x[..10]);
    let mut time = sc::equality(&x[10..]);
    time.truncate(c.t);
    let mass = sum(&time);
    let mut implied = E::zero();
    if let Some(st) = witness {
        if c.control {
            for (i, &v) in time.iter().enumerate() {
                implied += v * times(&feat, &st.early[1 + j][l * c.n() + i * D..][..D]);
            }
            implied *= r;
        }
    } else {
        let h = contract_x(p, l, &time);
        let gate = address(p, l, j, &h, &feat);
        if c.control {
            if result.0 != mass {
                return Err("unweighted support".into());
            }
            implied = pole - result.1 - gate - r * mass;
        } else {
            if pole - result.1 != gate {
                return Err("raw gate endpoint".into());
            }
            let h = contract_x(p, l, &hadamard(&w.low, &time));
            let b = hadamard(&w.down[j * D..][..D], &feat);
            let target = up_read(p, l, j, &h, &b) + r * mass;
            if result.0 != target {
                return Err("weighted support".into());
            }
        }
    }
    Ok(End {
        time,
        feat,
        implied,
    })
}
fn bins(c: Shape, h: &[E]) -> Vec<i16> {
    let mut a = vec![0i16; 1 << c.late()];
    for (j, x) in h.iter().enumerate() {
        let digits = if c.control { 2 } else { 8 };
        for i in 0..digits {
            let u = x.coeffs[i / 4].to_canonical_u64();
            a[i * c.m() + j] = (((u >> (16 * (i % 4))) & 65535) as i32 - 32768) as i16;
        }
    }
    a
}
fn packed(c: Shape, mut x: Vec<E>, y: E) -> Result<(Vec<E>, E)> {
    let mut factor = E::one();
    for s in [el(1 << 16), el(1i64 << 32), E::new(F::zero(), F::one())] {
        factor *= E::one() + s;
        x.push(s * inv(E::one() + s)?);
        if c.control {
            break;
        }
    }
    Ok((x, y * inv(factor)? - el(BIAS)))
}
fn table(p: &Public, alpha: &Alphabet, r: E, z: [E; 2], mix: &[E]) -> Result<Vec<E>> {
    let c = p.c;
    let mut table = vec![E::zero(); c.m()];
    let success = table
        .par_chunks_mut(4096)
        .enumerate()
        .all(|(chunk, block)| {
            let mut prod = E::one();
            let mut prefix = Vec::with_capacity(block.len());
            for (i, b) in block.iter_mut().enumerate() {
                let (g, a) = alpha.entry(c, &p.labels, chunk * 4096 + i);
                let key = if c.control {
                    el(g) + scale(r, a)
                } else {
                    el(g)
                };
                let left = z[0] - key;
                let right = z[1] - key;
                let both = left * right;
                prefix.push((prod, both, if c.control { E::zero() } else { el(a) }));
                prod *= both;
                *b = mix[0] * right + mix[1] * left;
            }
            let Ok(mut invprod) = inv(prod) else {
                return false;
            };
            for (b, (before, both, f)) in block.iter_mut().rev().zip(prefix.into_iter().rev()) {
                *b = f + *b * (invprod * before);
                invprod *= both;
            }
            true
        });
    if !success {
        return Err("dictionary pole".into());
    }
    Ok(table)
}
