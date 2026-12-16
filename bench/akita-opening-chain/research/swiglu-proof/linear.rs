// Fold the separable high-digit contribution by channel first.
// The activation control adds three product terms on the original axes.
struct Term {
    a: Vec<E>,
    b: Vec<E>,
}
fn message(a: &[E], b: &[E]) -> [E; 2] {
    assert_eq!(a.len(), b.len());
    let mut r = [E::zero(); 2];
    for (p, q) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        r[0] += p[0] * q[0];
        r[1] += (p[1] + p[1] - p[0]) * (q[1] + q[1] - q[0]);
    }
    r
}
fn project_high(c: Shape, d: &[Direction], high: &[i16]) -> Vec<Term> {
    d.par_iter()
        .enumerate()
        .map(|(l, v)| {
            let mut a = vec![E::zero(); D];
            for (row, &b) in high[l * c.n()..].chunks_exact(D).zip(&v.high) {
                for (x, &y) in a.iter_mut().zip(row) {
                    *x += scale(b, y.into())
                }
            }
            Term {
                a,
                b: v.channel.clone(),
            }
        })
        .collect()
}
fn restore(c: Shape, d: &[Direction], high: &[i16], terms: &[Term], x: &[E]) -> Term {
    let width = c.n() / D;
    let feat = sc::equality(x);
    let mut a = vec![E::zero(); 32 * width];
    let mut b = a.clone();
    a[..L * width]
        .par_chunks_mut(width)
        .zip(b[..L * width].par_chunks_mut(width))
        .enumerate()
        .for_each(|(l, (u, v))| {
            let f = terms[l].b[0];
            for (i, row) in high[l * c.n()..][..c.n()].chunks_exact(D).enumerate() {
                u[i] = times(&feat, row);
                if i < c.t {
                    v[i] = d[l].high[i] * f
                }
            }
        });
    Term { a, b }
}
struct Extra<'a> {
    ends: &'a [End],
    r: E,
    mix: &'a [E],
}
fn activation(c: Shape, v: &[Direction], w: &Witness, x: &Extra, j: usize) -> Term {
    let a = w.early[j + 1]
        .par_iter()
        .with_min_len(4096)
        .map(|&v| el(v.into()))
        .collect();
    let mut b = vec![E::zero(); 1 << c.e()];
    b[..L * c.n()]
        .par_chunks_mut(c.n())
        .enumerate()
        .for_each(|(l, s)| {
            let end = &x.ends[3 * l + j];
            for (i, row) in s.chunks_exact_mut(D).take(c.t).enumerate() {
                let factor = x.mix[3 * l + j] * x.r * end.time[i];
                let start = i * J + j * D;
                for (k, y) in row.iter_mut().enumerate() {
                    *y =
                        weight(&v[l], i, j * D + k, w.parts[l].u[start + k]) + factor * end.feat[k];
                }
            }
        });
    Term { a, b }
}
fn at_point(p: &Public, v: &[Direction], extra: &Extra, x: &[E]) -> Vec<E> {
    let c = p.c;
    let feat = sc::equality(&x[..10]);
    let tau = sc::equality(&x[10..c.e() - 5]);
    let time = &tau[..c.t];
    let layers = sc::equality(&x[c.e() - 5..]);
    (0..L)
        .into_par_iter()
        .map(|l| {
            let mut weights =
                vec![layers[l] * inner(time, &v[l].high) * inner(&feat, &v[l].channel)];
            if c.control {
                let h = contract_x(p, l, &hadamard(time, &v[l].low));
                for j in 0..3 {
                    let end = &extra.ends[3 * l + j];
                    let b = hadamard(&feat, &v[l].down[j * D..][..D]);
                    let read = up_read(p, l, j, &h, &b);
                    let test = extra.r
                        * extra.mix[3 * l + j]
                        * inner(time, &end.time)
                        * inner(&feat, &end.feat);
                    weights.push(layers[l] * (read + test));
                }
            }
            weights
        })
        .reduce_with(|mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        })
        .unwrap()
}
struct Queries {
    x: Vec<E>,
    values: Vec<E>,
    late: (Vec<E>, E),
}
struct State {
    witness: Witness,
    bins: Vec<E>,
}
fn linear(
    ch: &mut impl ProofChannel,
    p: &Public,
    v: &[Direction],
    extra: Extra,
    mut target: E,
    mut table: Vec<E>,
    mut state: Option<State>,
) -> Result<Queries> {
    let c = p.c;
    let mut high = Vec::new();
    let mut act = Vec::new();
    if let Some(st) = &state {
        high = project_high(c, v, &st.witness.early[0]);
        if c.control {
            act = (0..3)
                .map(|j| activation(c, v, &st.witness, &extra, j))
                .collect();
        }
    }
    let mut point = Vec::new();
    let mut factor = E::one();
    let half = inv(el(2))?;
    for k in 0..c.e() {
        let mut msg = [E::zero(); 2];
        if k >= c.bits {
            factor *= half
        }
        if let Some(st) = &state {
            if k == 10 {
                high = vec![restore(c, v, &st.witness.early[0], &high, &point)];
            }
            if k < c.bits {
                msg = message(&st.bins, &table);
            } else {
                msg = [st.bins[0] * table[0] * factor; 2];
            }
            for a in &high {
                let m = message(&a.a, &a.b);
                msg[0] += m[0];
                msg[1] += m[1];
            }
            for m in act
                .par_iter()
                .map(|a| message(&a.a, &a.b))
                .collect::<Vec<_>>()
            {
                msg[0] += m[0];
                msg[1] += m[1];
            }
        }
        let r = sc::round(ch, 20001, k, &mut msg, &mut target)?;
        point.push(r);
        if k < c.bits {
            fold(&mut table, r);
            if let Some(st) = &mut state {
                fold(&mut st.bins, r)
            }
        }
        for a in &mut high {
            fold(&mut a.a, r);
            fold(&mut a.b, r)
        }
        act.par_iter_mut().for_each(|a| {
            fold(&mut a.a, r);
            fold(&mut a.b, r)
        });
    }
    let mut values = vec![E::zero(); c.columns() + 1];
    if let Some(st) = &state {
        for (s, t) in values.iter_mut().zip(high.iter().chain(&act)) {
            *s = t.a[0]
        }
        values[c.columns()] = st.bins[0];
    }
    exchange_extension_group::<F, E, _>(ch, site(20002, 0), &mut values)?;
    let last = values.pop().unwrap();
    let weights = if state.is_some() {
        high.iter().chain(&act).map(|x| x.b[0]).collect::<Vec<_>>()
    } else {
        at_point(p, v, &extra, &point)
    };
    if target != inner(&weights, &values) + last * table[0] * factor {
        return Err("joint endpoint".into());
    }
    let late = packed(c, point[..c.bits].to_vec(), last)?;
    Ok(Queries {
        x: point,
        values,
        late,
    })
}
#[derive(Default)]
struct Times {
    tree: f64,
    end: f64,
    table: f64,
    linear: f64,
}
struct Lookup<'a> {
    dir: &'a [Direction],
    r: E,
    goal: E,
    late: &'a [u8],
    alpha: &'a Alphabet,
}
fn reduce(
    ch: &mut impl ProofChannel,
    p: &Public,
    a: Lookup,
    state: Option<State>,
) -> Result<(Queries, Times)> {
    let c = p.c;
    let mut costs = Times::default();
    public_bytes(ch, site(1002, 0), a.late)?;
    let z = ext_challenges::<E, _>(ch, site(1002, 1), 2)?;
    let z = [z[0], z[1]];
    if z.contains(&E::zero()) {
        return Err("zero pole".into());
    }
    let mut total = [E::zero(); 2];
    let mut ends = Vec::new();
    for l in 0..L {
        for j in 0..3 {
            let t = Instant::now();
            let leaves = state
                .as_ref()
                .map(|s| frac_block(p, j, &s.witness.parts[l], &a.dir[l], a.r));
            let (values, x, v, pole) =
                paired(ch, 2000 + (3 * l + j) as u32 * 100, c.e() - 5, z, leaves)?;
            costs.tree += elapsed(t);
            let t = Instant::now();
            total[0] += values[0];
            total[1] += values[1];
            let end = endpoint(
                p,
                &a.dir[l],
                l,
                j,
                &x,
                pole,
                v,
                a.r,
                state.as_ref().map(|s| &s.witness),
            )?;
            if c.control {
                ends.push(end)
            }
            costs.end += elapsed(t);
        }
    }
    let t = Instant::now();
    let mix = ext_challenges::<E, _>(ch, site(20000, 0), 2 + ends.len())?;
    let mut goal = a.goal + mix[0] * total[0] + mix[1] * total[1];
    for (e, &m) in ends.iter().zip(&mix[2..]) {
        goal += m * e.implied
    }
    let w = table(p, a.alpha, a.r, z, &mix)?;
    costs.table = elapsed(t);
    let t = Instant::now();
    let extra = Extra {
        ends: &ends,
        r: a.r,
        mix: &mix[2..],
    };
    let queries = linear(ch, p, a.dir, extra, goal, w, state)?;
    costs.linear = elapsed(t);
    Ok((queries, costs))
}
