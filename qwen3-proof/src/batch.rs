//! Sumcheck on a sum of products sharing a rectangular evaluation point.
use crate::{
    check,
    gkr::{add, fold, message},
    pcs::E,
    wire::Wire,
    Result,
};
use jolt_field::Zero;
use rayon::prelude::*;

pub fn total<const D: usize>(v: &[Vec<[E; D]>]) -> E {
    v.par_iter()
        .map(|b| {
            b.iter().fold(E::zero(), |s, p| {
                s + if D == 2 {
                    p[0] * p[1]
                } else {
                    p[0] * p[1] * p[2]
                }
            })
        })
        .reduce(E::zero, |a, b| a + b)
}
pub struct Last<const D: usize> {
    pub point: Vec<E>,
    pub values: Vec<[E; D]>,
}

pub fn reduce<const D: usize>(
    io: &mut Wire,
    cols: usize,
    bits: usize,
    mut goal: E,
    mut v: Vec<Vec<[E; D]>>,
) -> Result<Last<D>> {
    let mut point = Vec::with_capacity(bits);
    if io.author {
        check(
            v.len() == cols && v.iter().all(|a| a.len() == 1 << bits),
            "sumcheck layout",
        )?
    }
    for _ in 0..bits {
        let msg = v
            .par_iter()
            .map(|b| message(b))
            .reduce(|| [E::zero(); 3], add);
        let r = io.round(&mut goal, msg, D)?;
        v.par_iter_mut().for_each(|b| fold(b, r));
        point.push(r);
    }
    let mut values = vec![[E::zero(); D]; cols];
    if io.author {
        for (row, b) in values.iter_mut().zip(v) {
            *row = b[0]
        }
    }
    io.fields(values.as_flattened_mut())?;
    let end = values.iter().fold(E::zero(), |s, p| {
        s + if D == 2 {
            p[0] * p[1]
        } else {
            p[0] * p[1] * p[2]
        }
    });
    check(end == goal, "sumcheck terminal")?;
    Ok(Last { point, values })
}

// Fold both axes of sum_i,j eq(r,i) G[i,j] eq(r,j).
fn prefix(io: &mut Wire, goal: &mut E, low: usize, mut g: Vec<E>) -> Result<Vec<E>> {
    let mut point = vec![];
    for bit in 0..low {
        let n = 1 << (low - bit);
        let mut msg = [E::zero(); 3];
        if io.author {
            for i in (0..n).step_by(2) {
                let p = i * (n + 1);
                msg[0] += g[p];
                msg[1] += g[p] + g[p + n + 1] - g[p + 1] - g[p + n];
            }
        }
        let r = io.round(goal, msg, 2)?;
        if io.author {
            for i in 0..n / 2 {
                for j in 0..n / 2 {
                    let p = i * 2 * n + 2 * j;
                    let line = crate::wire::line;
                    g[i * (n / 2) + j] =
                        line(line(g[p], g[p + 1], r), line(g[p + n], g[p + n + 1], r), r);
                }
            }
        }
        point.push(r);
    }
    Ok(point)
}

/// Stream one column per worker. Only the left factor must be a signed
/// short integer. The full contracted matrix fits in 256 pairs of i128s.
/// Each accumulator is bounded by 2^64 * 2^25 * 2^29 < 2^127.
pub fn streamed(
    io: &mut Wire,
    cols: usize,
    bits: usize,
    goal: E,
    make: impl Fn(usize) -> Vec<[E; 2]> + Sync,
) -> Result<Last<2>> {
    let low = (bits + cols.next_power_of_two().ilog2() as usize).saturating_sub(25);
    stream(io, cols, bits, goal, low, make)
}
fn stream(
    io: &mut Wire,
    cols: usize,
    bits: usize,
    mut goal: E,
    low: usize,
    make: impl Fn(usize) -> Vec<[E; 2]> + Sync,
) -> Result<Last<2>> {
    use crate::matrix::{accumulate, lift, words};
    use crate::pcs::P;
    check(
        low <= 4 && low <= bits && (cols << bits) <= 1 << 29,
        "streamed shape",
    )?;
    let n = 1usize << low;
    let g = if io.author && low > 0 {
        (0..cols)
            .into_par_iter()
            .map(|id| {
                let data = make(id);
                assert_eq!(data.len(), 1 << bits);
                let mut sums = vec![[0i128; 2]; n * n];
                let mut coeff = [[0; 2]; 16];
                for group in data.chunks_exact(n) {
                    for (v, b) in coeff.iter_mut().zip(group) {
                        *v = words(b[1])
                    }
                    for (row, [x, _]) in sums.chunks_exact_mut(n).zip(group) {
                        let raw = x.coeffs[0].to_canonical_u64();
                        let a = if raw > P / 2 {
                            raw.wrapping_sub(P) as i64
                        } else {
                            raw as i64
                        };
                        assert!(x.coeffs[1].is_zero() && a.unsigned_abs() < 1 << 25);
                        if a != 0 {
                            for (z, &w) in row.iter_mut().zip(&coeff) {
                                accumulate(z, w, a)
                            }
                        }
                    }
                }
                sums.into_iter().map(lift).collect::<Vec<_>>()
            })
            .reduce_with(|mut x, y| {
                for (a, b) in x.iter_mut().zip(y) {
                    *a += b
                }
                x
            })
            .unwrap()
    } else {
        vec![]
    };
    let mut point = prefix(io, &mut goal, low, g)?;
    let v = if io.author {
        let chi = crate::wire::eq(&point);
        (0..cols)
            .into_par_iter()
            .map(|id| {
                let v = make(id);
                if low == 0 {
                    return v;
                }
                v.chunks_exact(n)
                    .map(|xs| {
                        let mut a = [E::zero(); 2];
                        for (&t, [x, y]) in chi.iter().zip(xs) {
                            a[0] += t * *x;
                            a[1] += t * *y;
                        }
                        a
                    })
                    .collect()
            })
            .collect()
    } else {
        vec![]
    };
    let mut last = reduce(io, cols, bits - low, goal, v)?;
    point.append(&mut last.point);
    last.point = point;
    Ok(last)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::num;
    #[test]
    fn stream_matches_every_round() {
        let mut source = Wire::new("seed", b"coefficients", None).unwrap();
        let c = source.draw(8 * 64);
        let make = |i: usize| {
            (0..64)
                .map(|j| {
                    [
                        num(((i * 64 + j) * 167117 % 4_194_304) as i64 - 2_097_152),
                        c[i * 64 + j],
                    ]
                })
                .collect::<Vec<_>>()
        };
        let tables = (0..8).map(make).collect::<Vec<_>>();
        let goal = total(&tables);
        let mut io = Wire::new("test", b"prefix", None).unwrap();
        let a = reduce(&mut io, 8, 6, goal, tables).unwrap();
        let bytes = io.finish().unwrap();
        for low in 0..=4 {
            let mut io = Wire::new("test", b"prefix", None).unwrap();
            let b = stream(&mut io, 8, 6, goal, low, make).unwrap();
            assert_eq!(a.point, b.point);
            assert_eq!(a.values, b.values);
            assert_eq!(bytes, io.finish().unwrap());
        }
    }
}
