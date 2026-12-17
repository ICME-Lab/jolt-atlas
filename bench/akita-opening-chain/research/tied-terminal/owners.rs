// I0570. A minimum cover from alternating reachability.
type ArcTag = (usize, E);
fn owners(g: &[Vec<ArcTag>], mixed: bool) -> Vec<(bool, usize, Vec<ArcTag>)> {
    if !mixed {
        return g
            .iter()
            .enumerate()
            .flat_map(|(t, a)| a.iter().map(move |&(i, z)| (false, i, vec![(t, z)])))
            .collect();
    }
    const NONE: usize = usize::MAX;
    fn augment(
        t: usize,
        g: &[Vec<ArcTag>],
        m: &mut [usize],
        seen: &mut [usize],
        root: usize,
    ) -> bool {
        for &(i, _) in &g[t] {
            if seen[i] == root {
                continue;
            }
            seen[i] = root;
            if m[i] == NONE || augment(m[i], g, m, seen, root) {
                m[i] = t;
                return true;
            }
        }
        false
    }
    let mut m = vec![NONE; V];
    let mut seen = vec![NONE; V];
    let mut todo: Vec<_> = (0..g.len())
        .filter(|&t| !augment(t, g, &mut m, &mut seen, t))
        .collect();
    let matching = g.len() - todo.len();
    let mut reachable = vec![false; g.len()];
    while let Some(t) = todo.pop() {
        if reachable[t] {
            continue;
        }
        reachable[t] = true;
        for &(i, _) in &g[t] {
            todo.push(m[i]);
        }
    }
    let mut rows = vec![];
    let mut left = std::collections::BTreeMap::new();
    for (t, a) in g.iter().enumerate() {
        if !reachable[t] {
            rows.push((true, t, a.clone()))
        } else {
            for &(i, z) in a {
                left.entry(i).or_insert_with(Vec::new).push((t, z))
            }
        }
    }
    rows.extend(left.into_iter().map(|(i, a)| (false, i, a)));
    assert_eq!(rows.len(), matching);
    rows
}
fn exact(
    ch: &mut impl ProofChannel,
    p: &Data,
    w: Option<&[i16]>,
    edges: &[Edge],
    term: &Terminal,
) -> Result<(E, Vec<E>, Vec<E>)> {
    let clock = Instant::now();
    let bits = term.ids.len().next_power_of_two().ilog2() as usize;
    let point = ext_challenges::<E, _>(ch, site(2998, 0), bits + 10)?;
    let time = sc::equality(&point[..bits]);
    let c = sc::equality(&point[bits..]);
    let mut inputs = std::collections::BTreeMap::new();
    let mut read = E::zero();
    for (k, &id) in term.ids.iter().enumerate() {
        *inputs.entry(id).or_insert(E::zero()) += time[k];
        read += time[k]
            * term.initial[k * K..][..K]
                .iter()
                .zip(&c)
                .fold(E::zero(), |a, (&u, &v)| a + scale(v, u as i64));
    }
    let z = ext_challenges::<E, _>(ch, site(3000, 0), edges.len() + 1)?;
    let eta = z[edges.len()];
    let mut goal = eta * read;
    let mut g = vec![vec![]; p.n + 1];
    for (&(pos, v), &tag) in edges.iter().zip(&z) {
        goal += scale(tag, v);
        g[pos / V].push((pos % V, tag));
    }
    for a in &mut g {
        a.sort_unstable_by_key(|e| e.0)
    }
    g[p.n] = inputs.into_iter().map(|(i, b)| (i, b * eta)).collect();
    let rows = owners(&g, term.mixed);
    let slots = rows.len().next_power_of_two();
    let plan = elapsed(clock);
    let clock = Instant::now();
    let y = |t: usize, j: usize, b: E| {
        if t == p.n {
            c[j] * b
        } else {
            scale(b, p.y[t * K + j] as i64)
        }
    };
    let mut v = vec![];
    if let Some(w) = w {
        v.resize(K * slots, Pair::default());
        v.par_chunks_mut(slots).enumerate().for_each(|(j, part)| {
            let x = |i: usize| w[i * K + j] as i64;
            for (cell, (right, h, a)) in part.iter_mut().zip(&rows) {
                *cell = if *right {
                    [
                        a.iter().fold(E::zero(), |s, &(i, b)| s + scale(b, x(i))),
                        y(*h, j, E::one()),
                    ]
                } else {
                    [
                        el(x(*h)),
                        a.iter().fold(E::zero(), |s, &(t, b)| s + y(t, j, b)),
                    ]
                };
            }
        });
    }
    let form = elapsed(clock);
    let clock = Instant::now();
    let mut r = vec![];
    for k in 0..slots.ilog2() as usize {
        let t = subtag(ch, 3001, k, &mut goal, &mut two(&v))?;
        narrow(&mut v, t);
        r.push(t)
    }
    let mut s = vec![E::zero(); PAD];
    let mut ts = vec![E::zero(); p.n + 1];
    for ((right, h, a), b) in rows.iter().zip(sc::equality(&r)) {
        let (dst, other) = if *right {
            (&mut ts, &mut s)
        } else {
            (&mut s, &mut ts)
        };
        dst[*h] += b;
        for &(i, z) in a {
            other[i] += z * b
        }
    }
    let result: Vec<_> = (0..K)
        .map(|j| {
            ts.iter()
                .enumerate()
                .fold(E::zero(), |a, (t, &b)| a + y(t, j, b))
        })
        .collect();
    if w.is_some() {
        ensure(
            v.iter().map(|a| a[1]).eq(result.iter().copied()),
            "star point",
        )?
    }
    eprintln!(
        "join,{},{slots},{plan},{form},{}",
        rows.len(),
        elapsed(clock)
    );
    Ok((goal, s, result))
}
