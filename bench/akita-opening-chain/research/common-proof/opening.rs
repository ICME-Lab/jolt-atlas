// Contract equality at a block terminal against just the query index.
// The high half of a full head uses the suffix strictly after r.
impl Block {
    fn shifts(self, p: &Public, x: &[E], scale: E, w: &mut [E]) {
        let (low, middle) = match self {
            Self::Full(_) => (10, 19),
            Self::Window(_) => (7, 17),
            Self::Tail => (9, 9),
        };
        let col = sc::equality(&x[..low]);
        let row = sc::equality(&x[low..middle]);
        let high = sc::equality(&x[middle..]);
        let mut prefix = Vec::with_capacity(col.len());
        let mut sum = E::zero();
        for c in &col {
            sum += *c;
            prefix.push(sum);
        }
        for (a, v) in high.into_iter().enumerate() {
            let factor = scale * v;
            match self {
                Self::Full(first) => {
                    let h = p.full[first + a];
                    for (i, &q) in row.iter().enumerate() {
                        let u = factor * q;
                        w[h * T + i] += u * prefix[i];
                        w[h * T + T - 1 - i] += u * (E::one() - prefix[i]);
                    }
                }
                Self::Window(first) => {
                    let h = p.local[first + a];
                    for (i, &q) in row.iter().enumerate() {
                        w[h * T + i] += factor * q * prefix[i.min(127)];
                    }
                    if let Some(&h) = p.full.get(first + a) {
                        for i in 0..512 {
                            w[h * T + 512 + i] += factor * row[i / 64] * col[64 + i % 64];
                        }
                    }
                }
                Self::Tail => {
                    if let Some(&h) = p.full.get(a) {
                        for (i, &q) in col.iter().enumerate() {
                            w[h * T + 512 + i] += factor * q;
                        }
                    }
                }
            }
        }
    }
}
struct Times {
    tree: f64,
    term: f64,
    linear: f64,
}
struct State {
    c: Vec<E>,
    w: Witness,
    early: Vec<i16>,
}
fn reduce(
    ch: &mut impl ProofChannel,
    p: &Public,
    d: &Directions,
    commit: &[u8],
    s: E,
    compact: bool,
    state: Option<State>,
) -> Result<(Vec<Point>, Times)> {
    public_bytes(ch, site(1002, 0), commit)?;
    let poles = ext_challenges::<E, _>(ch, site(1002, 1), 2)?;
    let z = [poles[0], poles[1]];
    let mut total = [E::zero(); 2];
    let mut times = Times {
        tree: 0.,
        term: 0.,
        linear: 0.,
    };
    let mut ends = Vec::new();
    for (i, block) in blocks(p).into_iter().enumerate() {
        let clock = Instant::now();
        let v = state.as_ref().map(|st| block.leaves(p, &st.w.g, d));
        let (roots, x, out, pole) = paired(ch, 2000 + 100 * i as u32, block.bits(), z, v)?;
        times.tree += elapsed(clock);
        for k in 0..2 {
            total[k] += roots[k];
        }
        let mut delta = E::zero();
        if state.is_none() {
            let clock = Instant::now();
            let expected = block.read(p, d, &x, pole);
            if expected.0 != out.0 || (!compact && expected.1 != out.1) {
                return Err(format!("gap terminal {block:?}").into());
            }
            delta = expected.1 - out.1;
            times.term += elapsed(clock);
        }
        if compact {
            ends.push((block, x, delta));
        }
    }
    let clock = Instant::now();
    let mix = ext_challenges::<E, _>(ch, site(20000, 0), 2 + ends.len())?;
    let mut goal = d.target + mix[0] * total[0] + mix[1] * total[1];
    let mut w = vec![E::zero(); if compact { HALF } else { 0 }];
    for ((block, x, v), &r) in ends.into_iter().zip(&mix[2..]) {
        block.shifts(p, &x, r, &mut w);
        goal += v * r;
    }
    if compact {
        if let Some(st) = &state {
            goal += w
                .iter()
                .zip(&st.w.shifts)
                .fold(E::zero(), |a, (&b, &c)| a + scale(b, c));
        }
        let bias = d.layers.iter().fold(E::zero(), |a, l| a + l.high)
            + w.iter().fold(E::zero(), |a, &b| a + b);
        goal -= scale(bias, 32768);
    }
    let mut weight = Vec::with_capacity(B);
    for (x, &e) in p.e.iter().enumerate() {
        let key = el(x as i64);
        weight.push(
            scale(s, e.into())
                + el(p.previous(x))
                + mix[0] * inv(z[0] - key)?
                + mix[1] * inv(z[1] - key)?,
        );
    }
    let inputs = state.map(|a| (a.c, a.early));
    let points = linear(ch, inputs, &d.layers, w, weight, goal)?;
    times.linear = elapsed(clock);
    Ok((points, times))
}

// Joint sumcheck. The 17-coordinate term has constant weight 1/256
// over the last eight axes of the early sum. Avoid a dense H weight.
struct Product {
    a: Vec<E>,
    b: Vec<E>,
}
impl Product {
    fn add(&self, msg: &mut [E; 2]) {
        for (a, b) in self.a.chunks_exact(2).zip(self.b.chunks_exact(2)) {
            msg[0] += a[0] * b[0];
            msg[1] += (a[1] + a[1] - a[0]) * (b[1] + b[1] - b[0]);
        }
    }
    fn fold(&mut self, r: E) {
        fold(&mut self.a, r);
        fold(&mut self.b, r);
    }
}
// For a layer whose weight is alpha(time) beta(channel), keep just the
// projection onto alpha for the first ten rounds. Retain the separate
// shift plane since its row weights need not factor.
fn project(layers: &[Layer], w: &[E], early: &[i16]) -> Vec<Product> {
    let mut terms = layers
        .par_iter()
        .enumerate()
        .map(|(l, plane)| {
            let mut a = vec![E::zero(); O];
            for (row, &x) in early[l * N..][..N].chunks_exact(O).zip(&plane.alpha) {
                for (y, &z) in a.iter_mut().zip(row) {
                    *y += scale(x, z.into());
                }
            }
            Product {
                a,
                b: plane.beta.iter().map(|&b| b * plane.high).collect(),
            }
        })
        .collect::<Vec<_>>();
    let a = early[ACTIVE..][..N].iter().map(|&x| el(x.into())).collect();
    let mut b = Vec::with_capacity(N);
    b.extend_from_slice(w);
    b.extend(w.iter().map(|&x| scale(x, 65536)));
    terms.push(Product { a, b });
    terms
}
// Restore all layer and time axes at a single random channel point.
fn restore(layers: &[Layer], mut terms: Vec<Product>, early: &[i16], r: &[E]) -> Product {
    let eq = sc::equality(r);
    let shifts = terms.pop().unwrap();
    let mut a = vec![E::zero(); SOURCE / O];
    let mut b = vec![E::zero(); SOURCE / O];
    a[..L * T]
        .par_chunks_mut(T)
        .zip(b[..L * T].par_chunks_mut(T))
        .enumerate()
        .for_each(|(l, (a, b))| {
            let factor = terms[l].b[0];
            for (i, row) in early[l * N..][..N].chunks_exact(O).enumerate() {
                a[i] = row
                    .iter()
                    .zip(&eq)
                    .fold(E::zero(), |a, (&x, &y)| a + scale(y, x.into()));
                b[i] = layers[l].alpha[i] * factor;
            }
        });
    a[L * T..][..T].copy_from_slice(&shifts.a);
    b[L * T..][..T].copy_from_slice(&shifts.b);
    Product { a, b }
}
fn weight_at(point: &[E], layers: &[Layer], w: &[E]) -> E {
    let features = sc::equality(&point[..10]);
    let times = sc::equality(&point[10..20]);
    let planes = sc::equality(&point[20..]);
    let mut value = E::zero();
    for (&f, l) in planes.iter().zip(layers) {
        value += f * l.high * inner(&features, &l.beta) * inner(&times, &l.alpha);
    }
    let shift = inner(&sc::equality(&point[..19]), w);
    value + planes[L] * (E::one() + scale(point[19], 65535)) * shift
}
fn linear(
    ch: &mut impl ProofChannel,
    inputs: Option<(Vec<E>, Vec<i16>)>,
    layers: &[Layer],
    w: Vec<E>,
    mut weight: Vec<E>,
    mut goal: E,
) -> Result<Vec<Point>> {
    let compact = !w.is_empty();
    let prove = inputs.is_some();
    let (mut c, early) = inputs.unwrap_or_default();
    let mut products = if compact && prove {
        project(layers, &w, &early)
    } else {
        Vec::new()
    };
    let mut point = Vec::new();
    let half = inv(el(2))?;
    let mut factor = E::one();
    for k in 0..if compact { 25 } else { BITS } {
        if k >= BITS {
            factor *= half;
        }
        let mut msg = [E::zero(); 2];
        if prove {
            if k == 10 && compact {
                products = vec![restore(layers, products, &early, &point)];
            }
            for term in &products {
                term.add(&mut msg);
            }
            if k < BITS {
                for (a, b) in c.chunks_exact(2).zip(weight.chunks_exact(2)) {
                    msg[0] += a[0] * b[0];
                    msg[1] += (a[1] + a[1] - a[0]) * (b[1] + b[1] - b[0]);
                }
            } else {
                let term = c[0] * weight[0] * factor;
                msg[0] += term;
                msg[1] += term;
            }
        }
        let r = sc::round(ch, 20001, k, &mut msg, &mut goal)?;
        point.push(r);
        if k < BITS {
            fold(&mut weight, r);
            if prove {
                fold(&mut c, r);
            }
        }
        for term in &mut products {
            term.fold(r);
        }
    }
    let mut values = vec![E::zero(); 1 + usize::from(compact)];
    if prove {
        values[0] = c[0];
        if compact {
            values[1] = products[0].a[0];
        }
    }
    exchange_extension_group::<F, E, _>(ch, site(20002, 0), &mut values)?;
    let mut check = values[0] * weight[0] * factor;
    let late = packed(point[..BITS].to_vec(), values[0])?;
    let mut points = Vec::new();
    if compact {
        check += values[1] * weight_at(&point, layers, &w);
        points.push((point, values[1]));
    }
    if check != goal {
        return Err("joint linear terminal".into());
    }
    points.push(late);
    Ok(points)
}
