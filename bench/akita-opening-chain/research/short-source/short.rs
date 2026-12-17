// I0579. Keep the logical W until after the application has checked its claim.
use std::sync::OnceLock;
static WIDTH: OnceLock<u32> = OnceLock::new();
static FIX: OnceLock<Vec<(usize, i64)>> = OnceLock::new();
fn width() -> u32 {
    *WIDTH.get().unwrap()
}
fn corrections() -> Result<Vec<u8>> {
    let raw = fs::read("offsets")?;
    let (rows, rest) = raw.as_chunks::<6>();
    ensure(rest.is_empty(), "list length")?;
    let mut t = vec![];
    let mut next = 0;
    for b in rows {
        let i = u32::from_le_bytes(b[..4].try_into()?) as usize;
        let k = i16::from_le_bytes(b[4..].try_into()?) as i64;
        ensure(
            next <= i && i < V * K && width() == 8 && matches!(k, -1 | 1),
            "point",
        )?;
        t.push((i, k * 256));
        next = i + 1;
    }
    FIX.set(t).unwrap();
    Ok(raw)
}
fn short(v: &[i16]) -> Vec<i16> {
    if width() == 8 {
        v.iter().map(|&x| x as i8 as i16).collect()
    } else {
        v.to_vec()
    }
}
fn check_list(w: &[i16]) -> Result<()> {
    let mut entries = FIX.get().unwrap().iter();
    let h = 1i16 << (width() - 1);
    for (i, &x) in w.iter().enumerate() {
        if x < -h || x >= h {
            let delta = i64::from(x) - i64::from(x as i8);
            ensure(entries.next() == Some(&(i, delta)), "reconstruction")?;
        }
    }
    ensure(entries.next().is_none(), "extra point")
}
fn plane(x: &[E], mut claims: Vec<E>) -> Vec<E> {
    let p = sc::equality(&x[10..]);
    let c = sc::equality(&x[..10]);
    for &(i, d) in FIX.get().unwrap() {
        claims[i / (K * K)] -= scale(p[(i / K) % K] * c[i % K], d);
    }
    claims
}
// F3875. At fixed tail, position has two more channel bits than I0567.
fn short_partials(x: &[E], l: usize, halves: &[E]) -> Vec<E> {
    let mut y = halves.to_vec();
    let p = sc::equality(&x[10..19]);
    for &(i, d) in FIX.get().unwrap() {
        y[i / (K * 512) * K + i % K] -= scale(p[(i / K) % 512], d);
    }
    let a = sc::equality(&x[8..10]);
    let z = sc::equality(&x[..l]);
    let n = 256 / z.len();
    y.par_chunks_exact(K)
        .flat_map_iter(|row| {
            let a = &a;
            let z = &z;
            (0..n).map(move |j| {
                (0..4).fold(E::zero(), |s, h| {
                    let v = &row[256 * h + j * z.len()..];
                    s + a[h] * v.iter().zip(z).fold(E::zero(), |s, (&b, &t)| s + b * t)
                })
            })
        })
        .collect()
}
