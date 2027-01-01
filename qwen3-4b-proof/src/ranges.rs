//! F5546–F5551. One monic column test and one unpadded word product.
use crate::{
    check,
    gkr::{self, End},
    linear::{scaled, sum, Linear},
    model::*,
    wire::{eq, num, scale, Wire},
    Result,
};
use jolt_field::{One, Zero};
use qwen3_akita::E;
pub fn mark() -> E {
    E::new(Default::default(), One::one())
}
pub struct Ranges {
    pub plane: Vec<E>,
    pub time: [Vec<E>; 2],
    pub lane: [Vec<E>; 2],
}
fn digit_end(f: &mut Linear, z: &[E], end: End, tag: E, width: usize) {
    let u = end.x[width + 5];
    let left = E::one() - u;
    f.goal += tag * (end.v - left - u * z[1]);
    let factor = left * (z[0] - E::one()) - u;
    let col = eq(&end.x[..9]);
    let neg: Vec<E> = col
        .iter()
        .enumerate()
        .map(|(i, &v)| scale(v, -(i as i64)))
        .collect();
    let (p, m) = if width == 16 {
        (CNT, E::zero())
    } else {
        (CNT + 4, mark())
    };
    let t = eq(&end.x[9..19]);
    let low: Vec<_> = t
        .iter()
        .enumerate()
        .map(|(i, &x)| scale(x, -(((i * K) & ((1 << width) - 1)) as i64)))
        .collect();
    let a = f.grid(&t, &col);
    let b = f.grid(&low, &col);
    let c = f.grid(&t, &neg);
    for (j, z) in eq(&end.x[19..width + 5]).into_iter().enumerate() {
        let key = (j * M) & ((1 << width) - 1);
        let w = tag * z;
        f.signed(a, p + j, [w * (factor - left * (m + num(key as i64))); 4]);
        f.signed(b, p + j, [w * left; 4]);
        f.signed(c, p + j, [w * left; 4]);
    }
}
fn combine(v: &[E]) -> E {
    v.iter().rev().fold(E::one(), |x, &u| x * x * u)
}
impl Ranges {
    pub fn read(io: &mut Wire, f: &mut Linear, ones: &[u32; 32]) -> Result<Self> {
        let z = io.guarded(true)?;
        let mut product = E::one();
        let mut ends = vec![];
        for _ in 0..2 {
            let (roots, end) = gkr::range_tree(io, z[0], 30)?;
            product *= roots[0] * roots[1];
            ends.push(end);
        }
        let (v, c) = gkr::count_tree(io, 16)?;
        let (w, d) = gkr::count_tree(io, 20)?;
        check(
            product == combine(&v[..32]) * combine(&w[..32]),
            "word product",
        )?;
        for (j, &count) in ones.iter().enumerate() {
            let k = u64::from(count);
            check(
                v[32 + j] * w[32 + j]
                    == gkr::pow(z[1], (BASE + RAD) as u64 - k) * gkr::pow(z[1] - E::one(), k),
                "binary count product",
            )?;
        }
        let tag = io.draw(4);
        digit_end(f, &z, c, tag[0], 16);
        digit_end(f, &z, d, tag[1], 20);
        let mut r = Self {
            plane: Vec::with_capacity(WORDS),
            time: Default::default(),
            lane: Default::default(),
        };
        for (j, end) in ends.into_iter().enumerate() {
            f.goal += tag[2 + j] * end.v;
            r.lane[j] = eq(&end.x[..9]);
            r.time[j] = eq(&end.x[9..19]);
            r.plane.extend(scaled(&eq(&end.x[19..]), tag[2 + j]));
        }
        f.goal -= mark() * sum(&r.plane[WIDE..]);
        let grid = f.grid(&r.time[0], &r.lane[0]);
        for p in (0..AUX).chain(HEAD..CNT).chain(BAND..BAND + STRIPS) {
            f.unsigned(grid, p, [r.plane[p]; 4]);
        }
        // The last positive limb is a virtual 1023 minus its predecessor.
        // Cancel the redundant stored copy and check both endpoints.
        let offset = (2 * NEG + 3 * POS) / K;
        let t = &r.time[0];
        let mut a = vec![E::zero(); T];
        for j in offset..offset + POS / K {
            let u = r.plane[EXT] * t[j];
            a[j] -= u;
            a[j - POS / K] -= u;
            f.goal -= scale(u, 1023);
        }
        f.word(EXT, a, r.lane[0].clone());
        Ok(r)
    }
}
