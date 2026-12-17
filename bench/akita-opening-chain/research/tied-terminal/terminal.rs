// I0570. Last-stage transpose, with X and the update sum publicly supplied.
struct Terminal {
    ids: Vec<usize>,
    initial: Vec<i16>,
    mixed: bool,
}
fn previous(d: i64) -> Result<i64> {
    const B: i64 = 65536;
    ensure((B..=1 << 48).contains(&d), "ladder bounds")?;
    if d == B {
        return Ok(0);
    }
    let m = (((d + B - 1) / B) as u64).next_power_of_two() as i64;
    let q = m - 1;
    let first = (m * B / 2 - B + q - 1) / q + 1;
    ensure((d - B) % q == 0 && (d - B) / q >= first, "ladder step")?;
    Ok(if (d - B) / q == first {
        m * B / 2
    } else {
        d - q
    })
}
fn terminal(raw: &[u8], mixed: bool) -> Result<(Terminal, Vec<u8>)> {
    let mut src = raw;
    let _item = uint(&mut src)?;
    let (p, n) = (uint(&mut src)?, uint(&mut src)?);
    ensure(p > 0 && n > 0 && n <= 512 && p + n <= 2048, "lengths")?;
    let live = p + n - 1;
    let mut ids = (0..=live)
        .map(|_| uint(&mut src))
        .collect::<Result<Vec<_>>>()?;
    let stop = |v| matches!(v, 151643 | 151645);
    ensure(
        stop(ids.pop().unwrap()) && !ids[p..].iter().copied().any(stop),
        "stop",
    )?;
    let mut input = raw[..raw.len() - src.len()].to_vec();
    ensure(src.len() == 8 * live * (1 + 2 * K), "terminal size")?;
    let (ds, rest) = src.split_at(8 * live);
    let (xs, us) = rest.split_at(8 * live * K);
    let word = |s: &[u8], j: usize| i64::from_le_bytes(s[j * 8..][..8].try_into().unwrap());
    let mut initial = Vec::with_capacity(live * K);
    for t in 0..live {
        let d = word(ds, t);
        let a = previous(d)?;
        let mut energy = 4295i128 << 46;
        let loss = |b: i64| (i128::from(b) << 15).pow(2);
        let (mut hi, mut lo) = (loss(d), loss(a));
        for j in t * K..(t + 1) * K {
            let x = word(xs, j);
            ensure(x.unsigned_abs() < 1 << 56, "state bound")?;
            let delta = i128::from(x) - i128::from(word(us, j));
            ensure(
                delta.abs() <= 2048 << 24 && delta % (1 << 24) == 0,
                "input lift",
            )?;
            initial.push((delta >> 24) as i16);
            energy += i128::from(x).pow(2);
            let h = (x + d / 2).div_euclid(d);
            hi += i128::from(x - h * d).pow(2);
            if a > 0 {
                lo += i128::from(x - (x + a / 2).div_euclid(a) * a).pow(2)
            }
            ensure(h.unsigned_abs() <= 32786, "quotient")?;
            if t >= p - 1 {
                input.extend((h as i32).to_le_bytes())
            }
        }
        ensure(energy <= hi && (a == 0 || energy > lo), "crossing")?;
    }
    Ok((
        Terminal {
            ids,
            initial,
            mixed,
        },
        input,
    ))
}
