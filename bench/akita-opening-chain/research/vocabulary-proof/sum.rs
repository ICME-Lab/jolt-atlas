// I0565. All polynomials on a round share a challenge only after their messages.
fn subtag(
    ch: &mut impl ProofChannel,
    stage: u32,
    k: usize,
    goal: &mut E,
    msg: &mut [E],
) -> Result<E> {
    let site = site(stage, k);
    exchange_extension_group::<F, E, _>(ch, site, msg)?;
    let x = ext_challenge(ch, site)?;
    *goal = update(*goal, msg, x);
    Ok(x)
}
fn update(goal: E, m: &[E], t: E) -> E {
    let (a, c, d) = (m[0], m[1], m.get(2).copied().unwrap_or_default());
    a + t * (goal - a - a - c - d + t * (c + t * d))
}
type Pair = [E; 2];
type Cell = [E; 3];
fn plus<const N: usize>(x: [E; N], y: [E; N]) -> [E; N] {
    std::array::from_fn(|j| x[j] + y[j])
}
fn blend<const N: usize>(x: [E; N], y: [E; N], r: E) -> [E; N] {
    std::array::from_fn(|j| x[j] + r * (y[j] - x[j]))
}
fn narrow<const N: usize>(v: &mut Vec<[E; N]>, r: E) {
    if v.len() < 16384 {
        for i in 0..v.len() / 2 {
            v[i] = blend(v[2 * i], v[2 * i + 1], r);
        }
        v.truncate(v.len() / 2);
    } else {
        *v = v
            .par_chunks_exact(2)
            .with_min_len(2048)
            .map(|p| blend(p[0], p[1], r))
            .collect();
    }
}
fn two(v: &[Pair]) -> Pair {
    v.par_chunks_exact(2)
        .with_min_len(1024)
        .map(|z| {
            let [[a, b], [c, d]] = [z[0], z[1]];
            [a * b, (c - a) * (d - b)]
        })
        .reduce(Pair::default, plus)
}
fn three(v: &[Cell]) -> Cell {
    v.par_chunks_exact(2)
        .with_min_len(1024)
        .map(|z| {
            let [[x, a, b], [y, c, d]] = [z[0], z[1]];
            let h = y - x;
            let u = (c - a) * h;
            [x * (a * x + b), h * (a * h + (d - b)) + u * (x + x), u * h]
        })
        .reduce(Cell::default, plus)
}
fn exact(
    ch: &mut impl ProofChannel,
    p: &Data,
    w: Option<&[i16]>,
    edges: &[Edge],
) -> Result<(E, Vec<E>, Vec<E>)> {
    let count = edges.len();
    let slots = count.next_power_of_two();
    let z = ext_challenges::<E, _>(ch, site(3000, 0), count)?;
    let mut goal = edges
        .iter()
        .enumerate()
        .fold(E::zero(), |t, (k, &(_, v))| t + scale(z[k], v));
    let mut v: Vec<Pair> = match w {
        Some(w) => (0..slots * K)
            .into_par_iter()
            .map(|i| {
                let (j, k) = (i / slots, i % slots);
                if k >= count {
                    return Pair::default();
                }
                let pos = edges[k].0;
                [
                    el(w[(pos % V) * K + j] as i64),
                    scale(z[k], p.y[(pos / V) * K + j] as i64),
                ]
            })
            .collect(),
        None => vec![],
    };
    let mut point = vec![];
    for k in 0..slots.ilog2() as usize {
        let t = subtag(ch, 3001, k, &mut goal, &mut two(&v))?;
        narrow(&mut v, t);
        point.push(t);
    }
    let lam = sc::equality(&point);
    let mut s = vec![E::zero(); PAD];
    let mut ts = vec![E::zero(); p.n];
    for (k, &(pos, _)) in edges.iter().enumerate() {
        s[pos % V] += lam[k];
        ts[pos / V] += lam[k] * z[k];
    }
    let y: Vec<_> = (0..K)
        .map(|j| {
            ts.iter()
                .enumerate()
                .fold(E::zero(), |a, (i, &t)| a + scale(t, p.y[i * K + j] as i64))
        })
        .collect();
    if w.is_some() {
        ensure(v.iter().map(|a| a[1]).eq(y.iter().copied()), "edge point")?;
    }
    Ok((goal, s, y))
}
const LOW: usize = 5;
const BLOCK: usize = 1 << LOW;
fn seeded(s: &[E], y: &[E], w: Option<&[i16]>) -> Vec<Pair> {
    let Some(w) = w else { return vec![] };
    let mut v: Vec<Pair> = s.iter().map(|&a| [a, E::zero()]).collect();
    v.par_chunks_mut(BLOCK).enumerate().for_each(|(b, part)| {
        if part.iter().any(|p| p[0] != E::zero()) {
            for (i, x) in part.iter_mut().enumerate() {
                x[1] = w[(b * BLOCK + i) * K..][..K]
                    .iter()
                    .zip(y)
                    .fold(E::zero(), |a, (&u, &v)| a + scale(v, u as i64));
            }
        }
    });
    v
}
// Compute W at the first five low row bits. The retained partials
// support both sparse restoration and all dense model evaluations.
fn restore(low: &[E], v: &mut [Pair], y: &[E], w: &[i16]) -> Vec<E> {
    let z = sc::equality(low);
    let mut u = vec![E::zero(); M * K / BLOCK * K];
    u.par_chunks_mut(K).enumerate().for_each(|(b, d)| {
        for (i, &t) in z.iter().enumerate() {
            for (q, &x) in d.iter_mut().zip(&w[(b * BLOCK + i) * K..]) {
                *q += scale(t, x as i64);
            }
        }
    });
    v.par_iter_mut()
        .zip(u.par_chunks_exact(K))
        .for_each(|(p, q)| {
            p[1] = q.iter().zip(y).fold(E::zero(), |s, (&x, &y)| s + x * y);
        });
    u
}
fn final_rows(u: &[E], high: &[E]) -> Vec<E> {
    let z = sc::equality(high);
    let mut w = vec![E::zero(); M * K];
    w.par_chunks_mut(K)
        .zip(u.par_chunks_exact(z.len() * K))
        .for_each(|(x, g)| {
            for (&t, v) in z.iter().zip(g.chunks_exact(K)) {
                for (m, &y) in x.iter_mut().zip(v) {
                    *m += t * y;
                }
            }
        });
    w
}
fn channel(
    ch: &mut impl ProofChannel,
    mut goal: E,
    mut x: Vec<E>,
    w: Option<Vec<E>>,
    row: &[E],
) -> Result<(Vec<E>, Vec<E>)> {
    let mut v: Vec<Pair> = w
        .as_ref()
        .map(|b| b.iter().zip(&x).map(|(&a, &b)| [a, b]).collect())
        .unwrap_or_default();
    let mut point = vec![];
    for k in 0..10 {
        let r = subtag(ch, 3020, k, &mut goal, &mut two(&v))?;
        narrow(&mut v, r);
        fold(&mut x, r);
        point.push(r);
    }
    let mut values = vec![E::zero(); M];
    if w.is_some() {
        for (a, b) in values.iter_mut().zip(&v) {
            *a = b[0];
        }
    }
    exchange_extension_group::<F, E, _>(ch, site(3021, 0), &mut values)?;
    ensure(
        x.len() == M
            && x.iter()
                .zip(&values)
                .fold(E::zero(), |s, (&a, &b)| s + a * b)
                == goal,
        "joint model",
    )?;
    point.extend_from_slice(row);
    Ok((point, values))
}
// Each complete chunk has its own point, with a fresh merge after the terminals.
struct Chunk {
    point: Vec<E>,
    value: E,
    weight: E,
}
fn layout(n: usize) -> Vec<usize> {
    let mut t = n;
    let mut a = vec![];
    while t > 0 {
        let s = t.min(1 << 21);
        t -= s;
        a.push(s.next_power_of_two().max(16384));
    }
    a
}
fn padded(mut low: Vec<u16>) -> (Vec<[u16; 2]>, Vec<u8>) {
    let n: usize = layout(low.len()).iter().sum();
    low.resize(n, 0);
    let mut count = vec![0u32; 65536];
    for &x in &low {
        count[x as usize] += 1;
    }
    let words = low.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
    (
        words,
        count.into_iter().flat_map(u32::to_le_bytes).collect(),
    )
}
fn membership(
    ch: &mut impl ProofChannel,
    n: usize,
    hist: &[u8],
    words: Option<&[[u16; 2]]>,
) -> Result<Vec<Chunk>> {
    let sizes = layout(n);
    ensure(
        hist.len() == 65536 * 4 && sizes.len() <= 40,
        "histogram shape",
    )?;
    let z = ext_challenges::<E, _>(ch, site(1, 0), 2)?;
    let mut rhs = [E::one(); 2];
    let mut total = 0;
    for (i, &bytes) in hist.as_chunks::<4>().0.iter().enumerate() {
        let k = u32::from_le_bytes(bytes);
        total += k as usize;
        for j in 0..2 {
            let x = z[j] - el(i as i64);
            ensure(x != E::zero(), "range pole")?;
            if k > 0 {
                rhs[j] *= power(x, k);
            }
        }
    }
    ensure(total == sizes.iter().sum::<usize>(), "histogram count")?;
    let mut lhs = [E::one(); 2];
    let mut off = 0;
    let mut chunks = vec![];
    for (a, &size) in sizes.iter().enumerate() {
        let (roots, (point, value)) = product(
            ch,
            10 + 32 * a as u32,
            size.ilog2() as usize,
            [z[0], z[1]],
            words.map(|v| &v[off / 2..][..size / 2]),
        )?;
        for j in 0..2 {
            lhs[j] *= roots[j];
        }
        chunks.push(Chunk {
            point,
            value,
            weight: E::zero(),
        });
        off += size;
    }
    ensure(lhs == rhs, "range product")?;
    let z = ext_challenges::<E, _>(ch, site(2000, 0), chunks.len())?;
    for (a, r) in chunks.iter_mut().zip(z) {
        a.weight = r;
    }
    Ok(chunks)
}
