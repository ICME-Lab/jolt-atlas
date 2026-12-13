// Trusted local replay. One cubic evaluation of all product outputs and
// lookup counts, followed by a quadratic opening of the same commitment.
use super::*;
use std::{
    io::Write,
    process::{Command, Stdio},
    time::Instant,
};
type T = [F; 3];
fn base(a: F) -> T {
    [a, F::zero(), F::zero()]
}
fn add(a: T, b: T) -> T {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: T, b: T) -> T {
    std::array::from_fn(|i| a[i] - b[i])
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
fn eq3(p: &[T]) -> Vec<T> {
    let mut v = Vec::with_capacity(1 << p.len());
    v.push(base(F::one()));
    for &x in p {
        for j in 0..v.len() {
            let r = mul(v[j], x);
            v[j] = sub(v[j], r);
            v.push(r)
        }
    }
    v
}
fn project3(a: &[F], w: &[T], width: usize) -> Vec<T> {
    assert_eq!(a.len(), w.len() * width);
    let mut out = vec![base(F::zero()); width];
    for (r, &c) in a.chunks_exact(width).zip(w) {
        for (x, &f) in out.iter_mut().zip(r) {
            *x = add(*x, scale(c, f))
        }
    }
    out
}
fn bytes(x: T) -> [u8; 24] {
    let mut a = [0; 24];
    for (i, f) in x.into_iter().enumerate() {
        a[8 * i..8 * i + 8].copy_from_slice(&f.to_canonical_u64().to_le_bytes());
    }
    a
}
fn random(h: &mut Sha3_256) -> F {
    loop {
        let d = h.clone().finalize();
        h.update(d);
        let v = u64::from_le_bytes(d[..8].try_into().unwrap());
        if v < 18446744073709551557 {
            return F::from_u64(v);
        }
    }
}
fn project2(a: T, w: [E; 3]) -> E {
    lift(a[0]) + w[1] * lift(a[1]) + w[2] * lift(a[2])
}
// Evaluate the terminal coefficient in K tensor L. Keep the two L
// coordinates as cubics and reduce b²=2 at every multiplication.
fn terminal(r: &[T], z: &[E], w: [E; 3]) -> E {
    let one = base(F::one());
    let (mut a, mut b) = (one, base(F::zero()));
    for (&x, &s) in r.iter().zip(z) {
        let l = sub(one, x);
        let d = sub(x, l);
        let (c, f) = (add(l, scale(d, s.c0())), scale(d, s.c1()));
        let bf = mul(b, f);
        (a, b) = (add(mul(a, c), add(bf, bf)), add(mul(a, f), mul(b, c)));
    }
    project2(a, w) + E::new(F::zero(), F::one()) * project2(b, w)
}
fn replay_direct(
    h: &Sha3_256,
    r: &[T],
    w: [E; 3],
    t: T,
    msg: &[[E; 2]],
    v: E,
) -> Result<(Vec<E>, Vec<u8>)> {
    if msg.len() != r.len() {
        return Err("round count".into());
    }
    let mut h = h.clone();
    let mut claim = project2(t, w);
    let mut z = vec![];
    for &m in msg {
        let x = round(&mut h, m);
        z.push(x);
        claim = m[0] + x * (claim - m[0] - m[0] + (x - e(1)) * m[1]);
    }
    if claim != terminal(r, &z, w) * v {
        return Err("terminal mismatch".into());
    }
    absorb(&mut h, v);
    Ok((z, h.finalize().to_vec()))
}
pub(super) fn bridge(
    dir: &str,
    products: &[Product],
    y: &[F],
    end: usize,
    h: &mut Sha3_256,
) -> Result<Option<(Vec<E>, E, Vec<u8>)>> {
    let bits = y.len().ilog2() as usize;
    let clock = Instant::now();
    let r: Vec<T> = (0..bits)
        .map(|_| std::array::from_fn(|_| random(h)))
        .collect();
    let eq = eq3(&r);
    let eval = |n: usize| {
        eq[..n]
            .iter()
            .zip(y)
            .fold(base(F::zero()), |s, (&a, &x)| add(s, scale(a, x)))
    };
    let t = eval(y.len());
    let target = eval(end);
    let (mut l, mut b) = (vec![], vec![]);
    for p in products {
        let n = p.cols.ilog2() as usize;
        let col = eq3(&r[..n]);
        let row = eq3(&r[n..]);
        let i = p.start / p.cols;
        l.extend(project3(&p.x, &row[i..i + p.rows], p.inner));
        b.extend(project3(&p.w, &col, p.inner));
    }
    let actual = l
        .iter()
        .zip(&b)
        .fold(base(F::zero()), |s, (&a, &x)| add(s, mul(a, x)));
    if actual != target {
        return Ok(None);
    }
    let n = l.len().next_power_of_two();
    h.update(bytes(t));
    h.update(bytes(target));
    let mut input = h.clone().finalize().to_vec();
    input.extend((n as u64).to_le_bytes());
    input.extend(bytes(target));
    for mut v in [l, b] {
        v.resize(n, base(F::zero()));
        for a in v {
            input.extend(bytes(a))
        }
    }
    let prep = clock.elapsed();
    let mut child = Command::new(std::path::Path::new(dir).join("model-psc"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(&input)?;
    let out = child.wait_with_output()?;
    if !out.status.success() || out.stdout.is_empty() {
        return Err("native PSC failed".into());
    }
    h.update(&out.stdout);
    let w = [e(1), draw(h), draw(h)];
    let start = Instant::now();
    let mut a: Vec<_> = eq.into_iter().map(|x| project2(x, w)).collect();
    let mut y: Vec<_> = y.iter().copied().map(lift).collect();
    let mut ph = h.clone();
    let mut msg = vec![];
    for _ in 0..bits {
        let mut m = [e(0); 2];
        for (u, v) in a.chunks_exact(2).zip(y.chunks_exact(2)) {
            m[0] += u[0] * v[0];
            m[1] += (u[1] - u[0]) * (v[1] - v[0]);
        }
        let z = round(&mut ph, m);
        msg.push(m);
        contract(&mut a, z);
        contract(&mut y, z)
    }
    let elapsed = start.elapsed();
    let v = y[0];
    let check = |ms: &[[E; 2]], x| replay_direct(h, &r, w, t, ms, x);
    let (z, session) = check(&msg, v)?;
    assert_eq!(terminal(&r, &z, w), a[0]);
    for j in 0..bits * 2 {
        let mut bad = msg.clone();
        bad[j / 2][j % 2] += e(1);
        assert!(check(&bad, v).is_err())
    }
    assert!(check(&msg, v + e(1)).is_err());
    println!("projection_ms={} native_psc_with_controls_ms={} inner_width={n} psc_bytes={} direct_rounds={bits} direct_ms={} direct_bytes={} changed_rounds_rejected={} changed_end_rejected=1",prep.as_millis(),(start-clock-prep).as_millis(),out.stdout.len(),elapsed.as_millis(),32*bits+16,2*bits);
    Ok(Some((z, v, session)))
}
