// Sumcheck with lazily joined support, then one channel rebasing.
#[derive(Default, Copy, Clone)]
struct Cell {
    v: [E; 3],
    f: [E; 3],
}
fn plus(a: [E; 3], b: [E; 3]) -> [E; 3] {
    std::array::from_fn(|k| a[k] + b[k])
}
impl Cell {
    fn line(a: Self, b: Self, r: E) -> Self {
        Self {
            v: std::array::from_fn(|k| a.v[k] + r * (b.v[k] - a.v[k])),
            f: std::array::from_fn(|k| a.f[k] + r * (b.f[k] - a.f[k])),
        }
    }
    fn terms(self, b: Self, l: E, delta: E) -> [E; 3] {
        let x = self.v[0];
        let d = b.v[0] - x;
        let u = delta * d;
        let mut t0 = l * (x * x);
        let mut t2 = d * (l * d) + u * (x + x);
        for k in 0..3 {
            t0 += self.v[k] * self.f[k];
            t2 += (b.v[k] - self.v[k]) * (b.f[k] - self.f[k]);
        }
        [t0, t2, u * d]
    }
}
fn reduce_round(
    ch: &mut impl ProofChannel,
    stage: u32,
    index: usize,
    goal: &mut E,
    mut m: [E; 3],
    cubic: bool,
) -> Result<E> {
    let tag = site(stage, index);
    exchange_extension_group::<F, E, _>(ch, tag, &mut m[..if cubic { 3 } else { 2 }])?;
    let r = ext_challenge(ch, tag)?;
    let [a, c, d] = m;
    let b = *goal - a - a - c - d;
    *goal = a + r * (b + r * (c + r * d));
    Ok(r)
}
fn extra_cells(p: &Input, w: &Witness, d: &Direction) -> Vec<Cell> {
    let c = p.c;
    let mut v = vec![Cell::default(); c.t];
    for (t, cell) in v.iter_mut().enumerate() {
        cell.f[0] = d.time[t];
        cell.f[1] = d.hi_time[t];
    }
    for (h, f) in d.hi.iter().enumerate() {
        let a = &w.cols[c.cols() * S + h / K][h % K * c.t..][..c.t];
        for (entry, &x) in v.iter_mut().zip(a) {
            if x != 0 {
                for k in 0..2 {
                    entry.v[k] += scale(f[k], x.into())
                }
            }
        }
    }
    v
}
fn fold_cells(line: &mut [Cell], n: usize, r: E) {
    for i in 0..n / 2 {
        line[i] = Cell::line(line[2 * i], line[2 * i + 1], r)
    }
}
struct Terminal {
    time: Vec<E>,
    channel: Vec<E>,
    answers: Vec<E>,
}
struct Mask<'a> {
    fast: bool,
    bits: &'a [u8],
    z: &'a [i64],
}
fn joint(
    ch: &mut impl ProofChannel,
    p: &Input,
    a: &Side,
    w: Option<&Witness>,
    d: &Direction,
    mut goal: E,
    mut eta: Vec<E>,
    response: Mask,
) -> Result<(Terminal, f64)> {
    let c = p.c;
    let prove = w.is_some();
    let mut extra = if c.direct {
        w.map(|w| extra_cells(p, w, d)).unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut time = Vec::new();
    let mut mask = vec![];
    let mut clock = 0.;
    let mut stride = c.t;
    let mut table = if let Some(source) = w {
        if response.fast {
            stride = c.blocks();
            early(
                ch, p, a, source, d, &mut eta, &mut extra, &mut goal, &mut time,
            )?
        } else {
            (0..S * K * c.t)
                .into_par_iter()
                .with_min_len(1024)
                .map(|i| d.cell(p, a, source, i / c.t, i % c.t))
                .collect::<Vec<_>>()
        }
    } else {
        vec![]
    };
    for b in time.len()..=c.bits() {
        if !c.direct && (1 << (b)) == c.lanes() {
            let t = Instant::now();
            mask = join(ch, &mut goal, response.bits, response.z, a.parity, &time)?;
            table
                .par_chunks_exact_mut(stride)
                .with_min_len(64)
                .enumerate()
                .for_each(|(i, line)| {
                    for z in 0..c.blocks() {
                        for k in 0..2 {
                            line[z].f[k] += mask[i * c.blocks() + z][k]
                        }
                    }
                });
            clock = elapsed(t);
        }
        if b == c.bits() {
            break;
        }
        let n = c.t >> b;
        let mut m = table
            .par_chunks_exact(stride)
            .with_min_len(32)
            .enumerate()
            .map(|(i, line)| {
                let l = &eta[(i / K) * n..][..n];
                let mut z = [E::zero(); 3];
                for j in (0..n).step_by(2) {
                    z = plus(z, line[j].terms(line[j + 1], l[j], l[j + 1] - l[j]));
                }
                z
            })
            .reduce(|| [E::zero(); 3], plus);
        if prove && c.direct {
            for j in (0..n).step_by(2) {
                m = plus(m, extra[j].terms(extra[j + 1], E::zero(), E::zero()))
            }
        }
        let r = reduce_round(ch, 140, b, &mut goal, m, true)?;
        time.push(r);
        fold(&mut eta, r);
        table
            .par_chunks_exact_mut(stride)
            .with_min_len(64)
            .for_each(|line| fold_cells(line, n, r));
        if prove && c.direct {
            fold_cells(&mut extra, n, r)
        }
    }
    let mut cells = table
        .chunks_exact(stride)
        .map(|line| line[0])
        .collect::<Vec<_>>();
    drop(table);
    let mut extra_ans = [E::zero(); 2];
    if c.direct {
        if prove {
            extra_ans.copy_from_slice(&extra[0].v[..2])
        }
        exchange_extension_group::<F, E, _>(ch, site(181, 0), &mut extra_ans)?;
        let t = sc::equality(&time);
        goal -= extra_ans[0] * inner(&d.time, &t) + extra_ans[1] * inner(&d.hi_time, &t);
    }
    let mut channel = vec![];
    for b in 0..10 {
        let n = K >> b;
        let mut m = [E::zero(); 3];
        for (s, line) in cells.chunks_exact(K).enumerate() {
            for j in (0..n).step_by(2) {
                m = plus(m, line[j].terms(line[j + 1], eta[s], E::zero()))
            }
        }
        let r = reduce_round(ch, 185, b, &mut goal, m, false)?;
        for line in cells.chunks_exact_mut(K) {
            fold_cells(line, n, r)
        }
        channel.push(r);
    }
    let mut values = vec![E::zero(); c.cols() * S];
    if prove {
        for (s, v) in values.chunks_exact_mut(c.cols()).enumerate() {
            v.copy_from_slice(&cells[s * K].v[..c.cols()]);
        }
    }
    exchange_extension_group::<F, E, _>(ch, site(186, 0), &mut values)?;
    let public = d.terminal(p, a, &mask, &time, &channel);
    let mut implied = E::zero();
    for (s, v) in values.chunks_exact(c.cols()).enumerate() {
        if prove && public[s] != cells[s * K].f {
            return Err("public contraction".into());
        }
        implied += eta[s] * v[0] * v[0] + inner(v, &public[s][..c.cols()]);
    }
    if goal != implied {
        return Err("channel identity".into());
    }
    if c.direct {
        values.extend(extra_ans)
    }
    Ok((
        Terminal {
            time,
            channel,
            answers: values,
        },
        clock,
    ))
}
struct Opening {
    point: Vec<E>,
    values: Vec<E>,
}
fn rebase(
    ch: &mut impl ProofChannel,
    p: &Input,
    w: Option<&Witness>,
    d: &Direction,
    terms: Terminal,
) -> Result<Opening> {
    let c = p.c;
    let g = ext_challenges::<E, _>(ch, site(190, 0), terms.answers.len())?;
    let mut goal = inner(&g, &terms.answers);
    let mut f = vec![E::zero(); c.width() * K];
    let ce = sc::equality(&terms.channel);
    let low = K * S * c.cols();
    for i in 0..S * K {
        for k in 0..c.cols() {
            let idx = p.flat(i, k);
            let u = g[idx / K] * ce[i % K];
            f[idx] = u;
            if k < 2 {
                let h = p.hi(i, k);
                if h != UNKNOWN {
                    f[low + h] += scale(u, B)
                }
            }
        }
    }
    if c.direct {
        for (h, a) in d.hi.iter().enumerate() {
            f[low + h] += inner(&g[c.cols() * S..], a);
        }
    }
    let mut values = if let Some(w) = w {
        let te = sc::equality(&terms.time);
        (0..c.width() * K)
            .into_par_iter()
            .with_min_len(128)
            .map(|i| {
                let v = &w.cols[i / K][(i % K) * c.t..][..c.t];
                te.iter()
                    .zip(v)
                    .fold(E::zero(), |x, (&w, &y)| x + scale(w, y as i64))
            })
            .collect::<Vec<_>>()
    } else {
        vec![]
    };
    let mut point = terms.time;
    for b in 0..10 {
        let mut m = [E::zero(); 3];
        for (a, d) in values.chunks_exact(2).zip(f.chunks_exact(2)) {
            m[0] += a[0] * d[0];
            m[1] += (a[1] - a[0]) * (d[1] - d[0]);
        }
        let r = reduce_round(ch, 195, b, &mut goal, m, false)?;
        fold(&mut f, r);
        fold(&mut values, r);
        point.push(r);
    }
    values.resize(c.width(), E::zero());
    exchange_extension_group::<F, E, _>(ch, site(196, 0), &mut values)?;
    if goal != inner(&f, &values) {
        return Err("scatter identity".into());
    }
    Ok(Opening { point, values })
}
