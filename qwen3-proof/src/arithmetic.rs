//! Integer boundaries shared with the public verifier.
use crate::{
    check,
    model::{Constants, K},
    Result,
};
pub const B: i64 = 65536;
pub const EPS: i128 = 4295i128 << 46;
pub const MASS: i64 = 4096;
pub const X_LIMIT: i64 = 1 << 55;

pub fn rn(x: i64, d: i64) -> i64 {
    (x + d / 2).div_euclid(d)
}
pub fn r(stage: usize) -> i64 {
    if stage.is_multiple_of(2) {
        32768
    } else {
        8192
    }
}
pub fn bound(stage: usize) -> i64 {
    r(stage) + 16 + (r(stage) + 16383) / 16384
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ladder {
    pub d: i64,
    pub a: i64,
    pub k: u32,
    pub c: i64,
}
pub fn ladder(t: i64) -> Ladder {
    if t <= B {
        return Ladder {
            d: B,
            a: 0,
            k: 0,
            c: 0,
        };
    }
    let k = 64 - ((t - 1) / B).leading_zeros();
    let step = (1i64 << k) - 1;
    let left = (B << k) / 2;
    let first = (left - B + step - 1) / step + 1;
    let c = first.max((t - B + step - 1) / step);
    let d = B + step * c;
    Ladder {
        d,
        a: if c == first { left } else { d - step },
        k,
        c,
    }
}

pub fn sq(x: i64) -> i128 {
    i128::from(x) * i128::from(x)
}
pub fn score(t: i64, radius: i64, norm: i64, dot: i128) -> i128 {
    2 * i128::from(t) * dot - sq(t) * (i128::from(norm) + sq(radius)) + EPS
}

/// Two adjacent candidates suffice. The exact score, including the extremizer
/// at the predecessor, is checked separately from the square-root estimate.
pub fn direction(stage: usize, x: &[i64], h: &mut [i32]) -> Result<i64> {
    let radius = r(stage);
    check(
        x.len() == K && h.len() == K && x.iter().all(|v| v.unsigned_abs() < X_LIMIT as u64),
        "direction domain",
    )?;
    let s = EPS + x.iter().map(|&v| sq(v)).sum::<i128>();
    for n in [sq(radius) + 256, sq(radius)] {
        let p = ladder(((s - 1) / n).isqrt() as i64 + 1);
        check(p.d < (1 << 40), "direction denominator")?;
        let d = p.d;
        let mut norm = 0;
        let mut dot = 0i128;
        let mut previous = EPS - sq(p.a) * sq(radius);
        for (z, &v) in h.iter_mut().zip(x) {
            let y = rn(v, d);
            norm += y * y;
            dot += i128::from(y) * i128::from(v);
            *z = y as i32;
            if p.a == 0 {
                continue;
            }
            let j = rn(v, p.a);
            previous +=
                i128::from(p.a) * (2 * i128::from(j) * i128::from(v) - i128::from(p.a) * sq(j));
        }
        if score(d, radius, norm, dot) <= 0 {
            check(
                previous > 0 && i128::from(norm) <= sq(bound(stage)),
                "direction crossing",
            )?;
            return Ok(d);
        }
    }
    Err("missing direction crossing".into())
}

pub fn shaped(squares: i64) -> i64 {
    let d = (32 * squares + 4295).isqrt() * 128;
    if d < B {
        return d;
    }
    let mut q = ((d - 2) / (B - 1)).max(1);
    for s in [1, 2, 4, 8] {
        q |= q >> s
    }
    let c = (d - B + q - 1) / (2 * q);
    B + (2 * c + 1) * q
}

pub fn head(c: &Constants, l: usize, t: usize, key: bool, y: &[i32], out: &mut [i16]) -> i64 {
    let d = shaped(y.iter().map(|&x| i64::from(x).pow(2)).sum());
    let gains = &c.heads[(2 * l + usize::from(key)) * 128..];
    let phase = &c.phases[t * 128..];
    for i in 0..64 {
        let a = i64::from(y[i]) * i64::from(gains[i]);
        let b = i64::from(y[i + 64]) * i64::from(gains[i + 64]);
        let (u, v) = (i64::from(phase[i]), i64::from(phase[i + 64]));
        out[i] = rn(u * a - v * b, d).try_into().expect("bounded rotary");
        out[i + 64] = rn(u * b + v * a, d).try_into().expect("bounded rotary");
    }
    d
}

pub fn mass(c: &Constants, gap: i64) -> i64 {
    match gap {
        -1 => MASS + 1,
        0..131072 => i64::from(c.mass[gap as usize]),
        131072.. => 0,
        _ => unreachable!(),
    }
}
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Row {
    pub shift: i64,
    pub total: i64,
    pub predecessor: i64,
}
pub fn attention(c: &Constants, scores: &[i64]) -> Row {
    let high = *scores.iter().max().unwrap();
    let mut lo = high - 1;
    let mut hi = high + 32768;
    let sum = |shift: i64| scores.iter().map(|&s| mass(c, shift - s)).sum::<i64>();
    while hi > lo + 1 {
        let mid = lo + (hi - lo) / 2;
        if sum(mid) > MASS {
            lo = mid
        } else {
            hi = mid
        }
    }
    Row {
        shift: hi,
        total: sum(hi),
        predecessor: sum(lo),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nearest_ties_and_crossing() {
        for d in 1..65 {
            for x in -191..192 {
                let v = x - rn(x, d) * d;
                assert!(-d <= 2 * v && 2 * v < d);
            }
        }
        for k in 0..25 {
            let a = B << k;
            for t in (a - 4).max(B + 1)..a + 8 {
                let p = ladder(t);
                assert!(p.a < t && t <= p.d);
                assert_eq!(ladder(p.a).d, p.a);
                assert_eq!(ladder(p.d), p);
            }
        }
        for stage in 0..2 {
            let mut h = [1; K];
            let d = direction(stage, &[0; K], &mut h).unwrap();
            assert!(d >= B && h == [0; K]);
        }
    }
}
