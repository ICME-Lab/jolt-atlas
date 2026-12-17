enum Main {
    Linear(Direct),
    Grouped(Moments),
}
fn together(
    ch: &mut impl ProofChannel,
    p: &Data,
    m: &Map,
    chunks: &[Chunk],
    edges: &[Edge],
    w: Option<&[i16]>,
    r: Option<&[i32]>,
) -> Result<(Vec<E>, Vec<E>, [f64; 4])> {
    let timer = Instant::now();
    let (mut sg, s, y) = exact(ch, p, w, edges)?;
    let mut pairs = seeded(&s, &y, w);
    let exact_s = elapsed(timer);
    let timer = Instant::now();
    let mut main = if plain(p.mode) {
        Main::Linear(Direct::new(p, m, chunks, r)?)
    } else {
        Main::Grouped(Moments::new(ch, m, chunks, r)?)
    };
    let coeff_s = elapsed(timer);
    let timer = Instant::now();
    let mut partial = vec![];
    let mut point = vec![];
    let mut wc = 0.;
    for k in 0..10 {
        if k == LOW {
            let a = Instant::now();
            if let Some(w) = w {
                partial = restore(&point, &mut pairs, &y, w);
            }
            wc = elapsed(a);
        }
        let mut msg = [E::zero(); 5];
        msg[..2].copy_from_slice(&two(&pairs));
        let (goal, cubic) = match &mut main {
            Main::Linear(d) => {
                msg[2..4].copy_from_slice(&two(&d.v));
                (&mut d.goal, false)
            }
            Main::Grouped(d) => {
                if k == 7 {
                    d.pad(p);
                }
                msg[2..].copy_from_slice(&three(&d.v));
                let cubic = match p.mode {
                    DYADIC => k >= 2,
                    SMALL => k >= 4,
                    EXACT => k >= 5,
                    _ => true,
                };
                if !cubic {
                    ensure(msg[4] == E::zero(), "nonconstant leading coefficient")?;
                }
                (&mut d.goal, cubic)
            }
        };
        let site = site(3005, k);
        exchange_extension_group::<F, E, _>(ch, site, &mut msg[..if cubic { 5 } else { 4 }])?;
        let z = ext_challenge(ch, site)?;
        sg = update(sg, &msg[..2], z);
        *goal = update(*goal, &msg[2..], z);
        narrow(&mut pairs, z);
        match &mut main {
            Main::Linear(d) => narrow(&mut d.v, z),
            Main::Grouped(d) => narrow(&mut d.v, z),
        }
        point.push(z);
    }
    let row = sc::equality(&point);
    let (dense, mut x) = match main {
        Main::Linear(d) => d.finish(p, &row),
        Main::Grouped(mut d) => {
            for k in 10..18 + p.n.next_power_of_two().ilog2() as usize {
                let z = subtag(ch, 3006, k, &mut d.goal, &mut three(&d.v))?;
                narrow(&mut d.v, z);
                point.push(z);
            }
            d.finish(ch, p, m, &point)?
        }
    };
    let reduction = elapsed(timer) - wc;
    let timer = Instant::now();
    let eta = ext_challenge::<E, _>(ch, site(3010, 0))?;
    for (b, a) in x.chunks_mut(K).enumerate() {
        let tag = eta
            * s[b * K..][..K]
                .iter()
                .zip(&row)
                .fold(E::zero(), |z, (&v, &u)| z + v * u);
        for (u, &v) in a.iter_mut().zip(&y) {
            *u += tag * v;
        }
    }
    let matrix = w.map(|_| final_rows(&partial, &point[LOW..10]));
    let (pt, values) = channel(ch, dense + eta * sg, x, matrix, &point[..10])?;
    Ok((
        pt,
        values,
        [exact_s, coeff_s, reduction, wc + elapsed(timer)],
    ))
}
