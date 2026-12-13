// Clear synthetic qa matrix term. The PCS sees only ordinary base-table openings.
use super::*;
use std::time::Instant;
type T = [F; 3];
fn add(a: T, b: T) -> T {
    std::array::from_fn(|i| a[i] + b[i])
}
fn scale(a: T, x: F) -> T {
    a.map(|v| v * x)
}
fn mul([a, b, c]: T, [d, e, f]: T) -> T {
    let h = b * f + c * e;
    [
        a * d + h,
        a * e + b * d + h + c * f,
        a * f + b * e + c * d + c * f,
    ]
}
fn lift(x: F) -> E {
    E::new(x, F::zero())
}
fn bar(x: E) -> E {
    E::new(x.c0(), -x.c1())
}
fn beta() -> E {
    E::new(F::zero(), F::one())
}
fn one() -> T {
    [F::one(), F::zero(), F::zero()]
}
fn sample(hash: &mut Sha3_256) -> F {
    loop {
        let b = hash.clone().finalize();
        hash.update(b);
        let v = u64::from_le_bytes(b[..8].try_into().unwrap());
        if v < 18446744073709551557 {
            return F::from_u64(v);
        }
    }
}
fn draw(h: &mut Sha3_256) -> E {
    E::new(sample(h), sample(h))
}
struct Query3 {
    hash: Sha3_256,
    x: T,
    cols: Vec<T>,
    second: Option<Box<Query3>>,
}
fn query3(commit: &[u8], seg: u8) -> Query3 {
    let mut hash = Sha3_256::new();
    hash.update(b"qa-mixed-v2/fp64/u3=u+1/b2=2");
    hash.update([ROW_BITS as u8, COL_BITS as u8, GROUP as u8, seg]);
    hash.update(commit);
    let mut theta = vec![];
    for j in 0..GROUP * K {
        let mut h = hash.clone();
        h.update((j as u64).to_le_bytes());
        // FlashProve BitsDraw::trits, stored with offset one. Each byte
        // yields four independent trits under uniform input, low bits first.
        for &v in h.finalize().iter() {
            for k in 0..4 {
                theta.push([1u8, 2, 1, 0][((v >> (2 * k)) & 3) as usize]);
            }
        }
    }
    hash.update(&theta);
    let chi = std::array::from_fn(|_| sample(&mut hash));
    let cols = theta
        .chunks_exact(128)
        .map(|col| {
            col.iter().rev().fold([F::zero(); 3], |v, &b| {
                let mut a = mul(v, chi);
                a[0] += F::from_u64(b as u64) - F::one();
                a
            })
        })
        .collect();
    let mut x = chi;
    for _ in 0..7 {
        x = mul(x, x)
    }
    Query3 {
        hash,
        x,
        cols,
        second: None,
    }
}
// Bind both public statements before combining the two distinct row geometries.
fn joint(commit: &[u8], targets: [T; 2]) -> (Query3, T) {
    let mut a = query3(commit, 0);
    let mut b = query3(commit, 1);
    a.hash.update(b"joint-qa-v1");
    a.hash.update(b.hash.clone().finalize());
    for t in targets {
        for v in t {
            a.hash.update(v.to_canonical_u64().to_le_bytes());
        }
    }
    let alpha = std::array::from_fn(|_| sample(&mut a.hash));
    for c in &mut b.cols {
        *c = mul(alpha, *c)
    }
    a.second = Some(Box::new(b));
    (a, add(targets[0], mul(alpha, targets[1])))
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Rows,
    Conj,
    Direct,
}
#[derive(Clone)]
struct Proof {
    partial: Vec<E>,
    rounds: Vec<[E; 2]>,
    ends: Vec<Vec<E>>,
}
struct Start {
    hash: Sha3_256,
    claim: E, // term coefficients on the even and odd base entries
    weights: Vec<[[E; 3]; 2]>,
}
fn dot(x: T, w: [E; 3]) -> E {
    (0..3)
        .map(|i| lift(x[i]) * w[i])
        .fold(E::zero(), |a, b| a + b)
}
fn start(q: &Query3, t: T, m: Mode, p: &[E]) -> Result<Start> {
    let mut hash = q.hash.clone();
    hash.update([m as u8]);
    for v in t {
        hash.update(v.to_canonical_u64().to_le_bytes())
    }
    if m == Mode::Rows {
        if p.len() != 6 || (0..3).any(|i| p[i].c0() + p[i + 3].c1() != t[i]) {
            return Err("partial recombination".into());
        }
        for &v in p {
            absorb(&mut hash, v)
        }
    } else if !p.is_empty() {
        return Err("unexpected partials".into());
    }
    let w = [E::one(), draw(&mut hash), draw(&mut hash)];
    let mut claim = dot(t, w);
    let weights = match m {
        Mode::Rows => {
            let v = std::array::from_fn(|_| draw(&mut hash));
            claim = (0..3).fold(E::zero(), |s, i| s + p[i] * w[i] + p[i + 3] * v[i]);
            vec![[w, v]]
        }
        Mode::Conj => {
            let half = E::from_u64(2).inverse().unwrap();
            let a = w.map(|v| v * half);
            let ib = beta().inverse().unwrap();
            vec![[a, a.map(|v| v * ib)], [a, a.map(|v| -v * ib)]]
        }
        Mode::Direct => vec![[w, w]],
    };
    Ok(Start {
        hash,
        claim,
        weights,
    })
}
fn bind(h: &mut Sha3_256, msg: [E; 2]) -> E {
    for x in msg {
        absorb(h, x)
    }
    draw(h)
}
fn fold(v: &mut Vec<E>, z: E) {
    for i in 0..v.len() / 2 {
        v[i] = v[2 * i] + z * (v[2 * i + 1] - v[2 * i]);
    }
    v.truncate(v.len() / 2);
}
fn prove3(q: &Query3, data: &[Vec<F>], t: T, m: Mode) -> Result<Proof> {
    let mut coeff = vec![[F::zero(); 3]; R * K * GROUP];
    for source in std::iter::once(q).chain(q.second.as_deref()) {
        for (column, &l) in coeff.chunks_exact_mut(R).zip(&source.cols) {
            let mut v = l;
            for c in column {
                *c = add(*c, v);
                v = mul(v, source.x)
            }
        }
    }
    let mut p = Proof {
        partial: vec![],
        rounds: vec![],
        ends: vec![],
    };
    if m == Mode::Rows {
        p.partial = vec![E::zero(); 6];
        for (c, d) in coeff
            .chunks_exact(2)
            .zip(data.iter().flat_map(|a| a.chunks_exact(2)))
        {
            let g = E::new(d[0], d[1]);
            for j in 0..2 {
                for i in 0..3 {
                    p.partial[3 * j + i] += lift(c[j][i]) * g
                }
            }
        }
    }
    let mut s = start(q, t, m, &p.partial)?;
    let mut terms = vec![];
    for (k, w) in s.weights.iter().enumerate() {
        for (a, d) in coeff.chunks_exact(R * K).zip(data) {
            let (f, g): (Vec<E>, Vec<E>) = if m == Mode::Direct {
                (
                    a.iter().map(|&x| dot(x, w[0])).collect(),
                    d.iter().copied().map(lift).collect(),
                )
            } else {
                (
                    a.chunks_exact(2)
                        .map(|x| dot(x[0], w[0]) + dot(x[1], w[1]))
                        .collect(),
                    d.chunks_exact(2)
                        .map(|x| E::new(x[0], if k == 0 { x[1] } else { -x[1] }))
                        .collect(),
                )
            };
            terms.push((f, g));
        }
    }
    while terms[0].0.len() > 1 {
        let mut msg = [E::zero(); 2];
        for (a, g) in &terms {
            for (x, y) in a.chunks_exact(2).zip(g.chunks_exact(2)) {
                msg[0] += x[0] * y[0];
                msg[1] += (x[1] - x[0]) * (y[1] - y[0]);
            }
        }
        let z = bind(&mut s.hash, msg);
        p.rounds.push(msg);
        for (a, g) in &mut terms {
            fold(a, z);
            fold(g, z)
        }
    }
    for group in terms.chunks_exact(GROUP) {
        p.ends.push(group.iter().map(|(_, v)| v[0]).collect());
    }
    Ok(p)
}

// Multiply K tensor L, stored as two K components. The public row factor
// is geometric, so the verifier only visits the columns and row bits.
fn tensor_mul([a, b]: [T; 2], [c, d]: [T; 2]) -> [T; 2] {
    [
        add(mul(a, c), scale(mul(b, d), F::from_u64(2))),
        add(mul(a, d), mul(b, c)),
    ]
}
fn terminal(q: &Query3, z: &[E], m: Mode, weights: &[[[E; 3]; 2]]) -> Result<Vec<Vec<E>>> {
    let skip = usize::from(m != Mode::Direct);
    let (row, col) = z.split_at(ROW_BITS - skip);
    let cw = lagrange_weights(col)?;
    let mut a = if skip == 1 { mul(q.x, q.x) } else { q.x };
    let mut r = [one(), [F::zero(); 3]];
    for &x in row {
        let delta = add(a, scale(one(), -F::one()));
        r = tensor_mul(r, [add(one(), scale(delta, x.c0())), scale(delta, x.c1())]);
        a = mul(a, a);
    }
    let mut out = vec![vec![]; weights.len()];
    for cols in q.cols.chunks_exact(K) {
        let mut v = [[F::zero(); 3]; 2];
        for (&l, &c) in cols.iter().zip(&cw) {
            v[0] = add(v[0], scale(l, c.c0()));
            v[1] = add(v[1], scale(l, c.c1()));
        }
        let f = tensor_mul(r, v);
        let y = f.map(|u| mul(u, q.x));
        for (j, w) in weights.iter().enumerate() {
            let eval = |u: [T; 2], w| dot(u[0], w) + beta() * dot(u[1], w);
            let mut c = eval(f, w[0]);
            if skip == 1 {
                c += eval(y, w[1])
            }
            out[j].push(c)
        }
    }
    if let Some(second) = &q.second {
        let extra = terminal(second, z, m, weights)?;
        for (a, b) in out.iter_mut().flatten().zip(extra.into_iter().flatten()) {
            *a += b;
        }
    }
    Ok(out)
}
struct Checks {
    points: Vec<Vec<E>>,
    values: Vec<Vec<E>>,
    sessions: Vec<Vec<u8>>,
    factors: Vec<Vec<E>>,
}
fn replay(q: &Query3, t: T, m: Mode, p: &Proof) -> Result<Checks> {
    let Start {
        mut hash,
        mut claim,
        weights,
    } = start(q, t, m, &p.partial)?;
    if p.rounds.len() != N - usize::from(m != Mode::Direct)
        || p.ends.len() != weights.len()
        || p.ends.iter().any(|v| v.len() != GROUP)
    {
        return Err("proof shape".into());
    }
    let mut z = vec![];
    for &[g0, lead] in &p.rounds {
        let r = bind(&mut hash, [g0, lead]);
        z.push(r);
        claim = g0 + r * (claim - g0 - g0 + (r - E::one()) * lead);
    }
    let factors = terminal(q, &z, m, &weights)?;
    let mut sum = E::zero();
    for (&c, &v) in factors.iter().flatten().zip(p.ends.iter().flatten()) {
        sum += c * v;
        absorb(&mut hash, v)
    }
    if sum != claim {
        return Err("terminal mismatch".into());
    }
    let mut checks = Checks {
        points: vec![],
        values: vec![],
        sessions: vec![],
        factors,
    };
    for (k, end) in p.ends.iter().enumerate() {
        let mut point = z.clone();
        let mut values = end.clone();
        if m != Mode::Direct {
            // g(r)=(1+b) f(b/(1+b),r). Conjugate only the tail point.
            if k == 1 {
                point = point.into_iter().map(bar).collect();
                values = values.into_iter().map(bar).collect()
            }
            let inv = (E::one() + beta()).inverse().unwrap();
            point.insert(0, beta() * inv);
            for v in &mut values {
                *v *= inv
            }
        }
        let mut h = hash.clone();
        h.update([k as u8]);
        checks.sessions.push(h.finalize().to_vec());
        checks.points.push(point);
        checks.values.push(values);
    }
    Ok(checks)
}
// Fixed clear EQ2 fixture from doorH. Only the prover reads .witness.
// Row powers at x=0 select the first row of each of 64 columns.
fn fixture(suffix: &str, count: usize) -> Result<Vec<T>> {
    let path = std::env::args().nth(2).ok_or("missing door fixture")?;
    let input = std::fs::read_to_string(path + suffix)?;
    let mut words = input.split_whitespace();
    let mut out = vec![[F::zero(); 3]; count];
    for a in out.iter_mut().flatten() {
        let v = words.next().ok_or("short fixture")?.parse::<u64>()?;
        if v >= 18446744073709551557 {
            return Err("noncanonical fixture".into());
        }
        *a = F::from_u64(v);
    }
    if words.next().is_some() {
        return Err("long fixture".into());
    }
    Ok(out)
}
pub(super) fn witness() -> Result<Vec<Vec<F>>> {
    let mut data = vec![vec![F::zero(); R * K]; GROUP];
    for (i, a) in fixture(".witness", 64)?.iter().enumerate() {
        for k in 0..3 {
            data[k][i * R] = a[k];
        }
    }
    Ok(data)
}
fn door_query(commit: &[u8]) -> Result<(Query3, T)> {
    let a = fixture("", 65)?;
    let mut hash = Sha3_256::new();
    hash.update(b"doorH-clear-EQ2-v1/u3=u+1/b2=2");
    hash.update([ROW_BITS as u8, COL_BITS as u8, GROUP as u8]);
    hash.update(commit);
    let mut cols = vec![[F::zero(); 3]; K * GROUP];
    for (i, &c) in a[1..].iter().enumerate() {
        for v in c {
            hash.update(v.to_canonical_u64().to_le_bytes());
        }
        for k in 0..3 {
            let mut basis = [F::zero(); 3];
            basis[k] = F::one();
            cols[k * K + i] = mul(c, basis);
        }
    }
    Ok((
        Query3 {
            hash,
            x: [F::zero(); 3],
            cols,
            second: None,
        },
        a[0],
    ))
}
pub(super) fn run(
    door: bool,
    commit: &[u8],
    data: &[Vec<F>],
    open: impl Fn(Vec<E>, Vec<E>, &[u8]) -> Result<Vec<u8>>,
    verify: impl Fn(Vec<E>, Vec<E>, &[u8], &[u8]) -> Result<()>,
) -> Result<()> {
    println!(
        "mixed qa clear synthetic commitment_bytes={} rows={R} cols={K} tables={GROUP}",
        commit.len()
    );
    let mut targets = [[F::zero(); 3]; 2];
    for seg in if door { 3..=3 } else { 0..=2 } {
        let (q, t) = if door {
            door_query(commit)?
        } else if seg == 2 {
            joint(commit, targets)
        } else {
            let q = query3(commit, seg);
            let t = &mut targets[seg as usize];
            for (&l, col) in q
                .cols
                .iter()
                .zip(data.iter().flat_map(|m| m.chunks_exact(R)))
            {
                let v = col
                    .iter()
                    .rev()
                    .fold([F::zero(); 3], |v, &f| add(mul(q.x, v), scale(one(), f)));
                *t = add(*t, mul(l, v));
            }
            (q, *t)
        };

        let before = Instant::now();
        let verifier_query = if door {
            let (v, u) = door_query(commit)?;
            assert_eq!(u, t);
            v
        } else if seg == 2 {
            joint(commit, targets).0
        } else {
            query3(commit, seg)
        };
        let query_ms = before.elapsed().as_secs_f64() * 1e3;
        for m in [Mode::Rows, Mode::Conj, Mode::Direct] {
            if door && m != Mode::Direct {
                continue;
            }
            let before = Instant::now();
            let p = prove3(&q, data, t, m)?;
            let prove_ms = before.elapsed().as_secs_f64() * 1e3;
            let before = Instant::now();
            let c = replay(&verifier_query, t, m, &p)?;
            let replay_ms = before.elapsed().as_secs_f64() * 1e3;
            let before = Instant::now();
            let proofs = (0..c.points.len())
                .map(|i| open(c.points[i].clone(), c.values[i].clone(), &c.sessions[i]))
                .collect::<Result<Vec<_>>>()?;
            let open_ms = before.elapsed().as_secs_f64() * 1e3;
            let check = |c: &Checks, proofs: &[Vec<u8>]| -> Result<()> {
                if c.points.len() != proofs.len() {
                    return Err("opening count".into());
                }
                for (i, proof) in proofs.iter().enumerate() {
                    verify(
                        c.points[i].clone(),
                        c.values[i].clone(),
                        &c.sessions[i],
                        proof,
                    )?
                }
                Ok(())
            };
            let before = Instant::now();
            check(&c, &proofs)?;
            let verify_ms = before.elapsed().as_secs_f64() * 1e3;
            if door {
                let (mut other, _) = door_query(commit)?;
                other.cols[0] = add(other.cols[0], one());
                assert!(replay(&other, t, m, &p).is_err());
            } else if seg == 2 {
                let mut bad = targets;
                bad[1] = add(bad[1], one());
                let (other, u) = joint(commit, bad);
                assert!(replay(&other, u, m, &p).is_err());
            } else {
                assert!(replay(&query3(commit, seg ^ 1), t, m, &p).is_err());
            }
            assert!(replay(&q, add(t, one()), m, &p).is_err());
            let mut bad = p.clone();
            bad.rounds[0][1] += E::one();
            assert!(replay(&q, t, m, &bad).is_err());
            let mut broken = proofs.clone();
            let i = broken[0].len() / 2;
            broken[0][i] ^= 1;
            assert!(check(&c, &broken).is_err());
            let mut forged = p.clone();
            forged.ends[0][0] += c.factors[0][1];
            forged.ends[0][1] -= c.factors[0][0];
            let altered = replay(&q, t, m, &forged)?;
            assert!(check(&altered, &proofs).is_err());
            if m == Mode::Rows {
                let mut bad = p.clone();
                bad.partial[0] += beta(); // unchanged diagonal
                assert!(start(&q, t, m, &bad.partial).is_ok());
                assert!(replay(&q, t, m, &bad).is_err());
            }
            if m == Mode::Conj {
                let mut wrong = replay(&q, t, m, &p)?;
                wrong.points[1] = wrong.points[0].clone();
                assert!(check(&wrong, &proofs).is_err());
            }
            let reduction = 16 * (p.partial.len() + 2 * p.rounds.len() + GROUP * p.ends.len());
            let pcs = proofs.iter().map(Vec::len).sum::<usize>();
            println!("seg={seg} mode={m:?} rounds={} points={} reduction_bytes={reduction} pcs_bytes={pcs} total={} query_ms={query_ms:.3} reduce_ms={prove_ms:.3} replay_ms={replay_ms:.3} open_ms={open_ms:.3} verify_ms={verify_ms:.3} verified=true rejected={}",p.rounds.len(),proofs.len(),pcs+reduction,if m==Mode::Direct{5}else{6});
        }
    }
    Ok(())
}
