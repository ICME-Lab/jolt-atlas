// Products at two poles share a bottom descent. The upper pole index
// is the last coordinate of x until the second-to-last descent ends.
fn product(
    ch: &mut impl ProofChannel,
    first: u32,
    bits: usize,
    z: [E; 2],
    words: Option<&[[u16; 2]]>,
) -> Result<([E; 2], Point)> {
    let mut levels = Vec::new();
    let mut roots = [E::zero(); 2];
    if let Some(words) = words {
        let n = 1usize << (bits - 1);
        if words.len() != n {
            return Err("range length".into());
        }
        let mut v = (0..n * 2)
            .into_par_iter()
            .with_min_len(4096)
            .map(|i| {
                let [a, b] = words[i & (n - 1)];
                let u = z[i / n];
                (u - el(a.into())) * (u - el(b.into()))
            })
            .collect::<Vec<_>>();
        while v.len() > 2 {
            let parent = v
                .par_chunks_exact(2)
                .with_min_len(2048)
                .map(|x| x[0] * x[1])
                .collect();
            levels.push(v);
            v = parent;
        }
        roots.copy_from_slice(&v);
    }
    exchange_extension_group::<F, E, _>(ch, site(first, 0), &mut roots)?;
    if roots.contains(&E::zero()) {
        return Err("zero range root".into());
    }
    let r = ext_challenge(ch, site(first, 1))?;
    let mut x = vec![r];
    let mut claim = roots[0] + r * (roots[1] - roots[0]);
    let mut previous = roots;
    let mut pole = E::zero();
    for depth in 1..=bits {
        let stage = first + depth as u32;
        let mut v = if depth == bits {
            let t = x.pop().unwrap();
            let dz = z[1] - z[0];
            let correction = t * (E::one() - t) * dz * dz;
            claim -= correction;
            previous.iter_mut().for_each(|a| *a -= correction);
            pole = z[0] + t * dz;
            words
                .map(|w| {
                    w.par_iter()
                        .with_min_len(2048)
                        .map(|q| q.map(|a| pole - el(a.into())))
                        .collect::<Vec<_>>()
                        .into_flattened()
                })
                .unwrap_or_default()
        } else {
            levels.pop().unwrap_or_default()
        };
        let mut y = Vec::with_capacity(x.len() + 1);
        for k in 0..x.len() {
            let prior = (k == 0).then_some(previous);
            let msg = if words.is_some() {
                tree_message(
                    &v,
                    &x[k..],
                    E::one(),
                    claim,
                    prior,
                    |a, b| *a * *b,
                    |d| (d[0] - d[2]) * (d[1] - d[3]),
                )
            } else {
                Quadratic::empty()
            };
            let t = msg.round(ch, stage, k, true, x[k], prior, &mut claim)?;
            if words.is_some() {
                fold_tree(&mut v, |a, b| a + t * (b - a));
            }
            y.push(t);
        }
        let mut child = if words.is_some() {
            [v[0], v[1]]
        } else {
            [E::zero(); 2]
        };
        exchange_extension_group::<F, E, _>(ch, site(stage, x.len()), &mut child)?;
        if claim != child[0] * child[1] {
            return Err("product terminal".into());
        }
        let t = ext_challenge(ch, site(stage, x.len() + 1))?;
        y.insert(0, t);
        claim = child[0] + t * (child[1] - child[0]);
        previous = child;
        x = y;
    }
    Ok((roots, (x, pole - claim)))
}
fn power(mut a: E, mut k: u32) -> E {
    let mut r = E::one();
    while k != 0 {
        if k & 1 != 0 {
            r *= a;
        }
        a *= a;
        k >>= 1;
    }
    r
}
fn range_claims(
    ch: &mut impl ProofChannel,
    side: &[u8],
    w: Option<&Witness>,
) -> Result<Vec<Point>> {
    let counts = side
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| as_u32(b))
        .collect::<Vec<_>>();
    if counts.len() != COUNT
        || counts.iter().map(|&v| u64::from(v)).sum::<u64>() != (ALLOC * 2) as u64
    {
        return Err("counts".into());
    }
    let x = ext_challenges::<E, _>(ch, site(1, 0), 2)?;
    let poles = [x[0], x[1]];
    let mut expected = [E::one(); 2];
    for (i, k) in counts.into_iter().enumerate() {
        for j in 0..2 {
            let b = poles[j] - el(i as i64);
            if b == E::zero() {
                return Err("range pole".into());
            }
            expected[j] *= power(b, k);
        }
    }
    let mut actual = [E::one(); 2];
    let mut endpoints = Vec::new();
    for i in 0..=L {
        let n = if i == L { 20 } else { 21 };
        let input = w.map(|a| &a.words[i * N..][..1 << (n - 1)]);
        let (roots, p) = product(ch, 5 + i as u32 * 30, n, poles, input)?;
        for k in 0..2 {
            actual[k] *= roots[k];
        }
        endpoints.push(p);
    }
    if actual != expected {
        return Err("range product".into());
    }
    Ok(endpoints)
}

struct Layer {
    alpha: Vec<E>,
    beta: Vec<E>,
    high: E,
    time: Vec<E>,
}
struct Directions {
    a: Vec<E>,
    v: Vec<E>,
    u: Vec<E>,
    prev: Vec<E>,
    max: Vec<i64>,
    layers: Vec<Layer>,
    target: E,
}
fn inner(x: &[E], y: &[E]) -> E {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).fold(E::zero(), |a, (&x, &y)| a + x * y)
}
fn directions(
    ch: &mut impl ProofChannel,
    p: &Public,
    side: &[u8],
    early: &[u8],
    compact: bool,
    w: Option<&Witness>,
) -> Result<Directions> {
    public_bytes(
        ch,
        site(0, 0),
        &digest(&[TAG, &p.id, &[compact as u8], side, early]),
    )?;
    let mut points = if compact {
        range_claims(ch, side, w)?
    } else {
        (0..=L)
            .map(|l| {
                Ok((
                    ext_challenges::<E, _>(ch, site(2, l), if l == L { 20 } else { 21 })?,
                    E::zero(),
                ))
            })
            .collect::<Result<Vec<_>>>()?
    };
    let lambda = ext_challenges::<E, _>(ch, site(1000, 0), L + 1)?;
    let (slack, mut y) = points.pop().unwrap();
    let t = slack[0];
    let mut weight = sc::equality(&slack[1..]);
    let mut max = vec![0; R];
    if !compact {
        let d = unpack(&side[ACTIVE * 4..(ACTIVE + R) * 4]);
        for (a, v) in weight.iter().zip(d) {
            y += *a * (el(v[0].into()) + scale(t, i64::from(v[1]) - i64::from(v[0])));
        }
        for (a, b) in max
            .iter_mut()
            .zip(side[(ACTIVE + R) * 4..].as_chunks::<4>().0)
        {
            *a = i32::from_le_bytes(*b).into();
        }
    }
    let constant = el(A) - scale(t, 2 * A + 1);
    let mut target = lambda[L] * y;
    for a in &mut weight[..R] {
        *a *= lambda[L];
        target -= *a * constant;
    }
    let mut layers = Vec::new();
    for (l, (x, v)) in points.into_iter().enumerate() {
        let beta = sc::equality(&x[1..11]);
        let alpha = sc::equality(&x[11..]);
        let low = if compact { E::one() - x[0] } else { E::one() };
        let high = if compact {
            lambda[l] * (x[0] - scale(low, 65536))
        } else {
            E::zero()
        };
        let time = alpha
            .iter()
            .map(|a| *a * (lambda[l] * low))
            .collect::<Vec<_>>();
        target += lambda[l] * v;
        let o = &p.o[l * N..][..N];
        let sum = o
            .par_chunks_exact(O)
            .enumerate()
            .map(|(i, row)| {
                let mut s = E::zero();
                for (j, &b) in row.iter().enumerate() {
                    let bias = if compact {
                        0
                    } else {
                        i64::from(as_u32(&side[(l * N + i * O + j) * 4..]))
                    };
                    s += scale(beta[j], FIX * i64::from(b) + bias - FIX / 2);
                }
                time[i] * s
            })
            .reduce(E::zero, |x, y| x + y);
        target += sum;
        layers.push(Layer {
            alpha,
            beta,
            high,
            time,
        });
    }
    // First contract the output coordinate of W, then each physical value row.
    let mut v = vec![E::zero(); R];
    let mut a = vec![E::zero(); R];
    let mut u = vec![E::zero(); R];
    let mut prev = vec![E::zero(); R];
    target -= v
        .par_chunks_mut(T)
        .zip(a.par_chunks_mut(T))
        .zip(u.par_chunks_mut(T))
        .zip(prev.par_chunks_mut(T))
        .enumerate()
        .map(|(h, (((v, a), u), prev))| {
            let l = h / 16;
            let layer = &layers[l];
            let mut coeff = [E::zero(); D];
            for (o, &b) in layer.beta.iter().enumerate() {
                let start = (l * O + o) * W + (h % 16) * D;
                for (c, &v) in coeff.iter_mut().zip(&p.w[start..][..D]) {
                    *c += scale(b, v.into());
                }
            }
            let mut anchor = E::zero();
            for i in 0..T {
                let raw = &p.v[(h / 2 * T + i) * D..][..D];
                v[i] = coeff
                    .iter()
                    .zip(raw)
                    .fold(E::zero(), |s, (&c, &x)| s + scale(c, x.into()));
                a[i] = layer.time[i];
                let center = v[i] * a[i];
                let b = weight[h * T + i];
                prev[i] = b * t;
                u[i] = prev[i] - b - center;
                anchor += center;
            }
            scale(anchor, A)
        })
        .reduce(E::zero, |x, y| x + y);
    Ok(Directions {
        a,
        v,
        u,
        prev,
        max,
        layers,
        target,
    })
}

// The two cross terms are fixed before s. Each live gap only needs
// one denominator and the predecessor weights also test membership.
fn histogram(p: &Public, g: &GapList, d: &Directions) -> Vec<[E; 2]> {
    (0..4usize)
        .into_par_iter()
        .map(|k| {
            let mut bins = vec![[E::zero(); 2]; B];
            for h in (k..H).step_by(4) {
                let mut it = g[h].iter();
                let local = p.mask[h / 2] != 0;
                let v = &d.v[h * T..][..T];
                for i in 0..T {
                    let n = pairs(local, i);
                    let a = h * T + i;
                    for r in 0..n {
                        let cell = &mut bins[*it.next().unwrap() as usize];
                        cell[0] += d.u[a] + d.a[a] * v[position(i, n, r)];
                        cell[1] += d.prev[a];
                    }
                }
                assert!(it.next().is_none());
            }
            bins
        })
        .reduce_with(|mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                x[0] += y[0];
                x[1] += y[1];
            }
            a
        })
        .unwrap()
}
fn combine(
    ch: &mut impl ProofChannel,
    p: &Public,
    d: &mut Directions,
    h: Option<Vec<[E; 2]>>,
) -> Result<(E, Option<Vec<E>>)> {
    let mut cross = [E::zero(); 2];
    if let Some(h) = &h {
        for (j, x) in h.iter().enumerate() {
            cross[0] += scale(x[0], p.previous(j));
            cross[1] += scale(x[1], p.e[j].into());
        }
    }
    exchange_extension_group::<F, E, _>(ch, site(1001, 0), &mut cross)?;
    let s = ext_challenge(ch, site(1001, 1))?;
    d.target = cross[0] + s * d.target + s * s * cross[1];
    for (x, y) in d.u.iter_mut().zip(&d.prev) {
        *x += s * *y;
    }
    for layer in &mut d.layers {
        layer.high *= s;
    }
    let c = h.map(|h| h.into_iter().map(|x| x[0] + s * x[1]).collect());
    Ok((s, c))
}
