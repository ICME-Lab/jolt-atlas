//! F5486–F5488. The auxiliary cross total is fixed before the last scalar.
use crate::{
    check,
    lead::Advice,
    linear::{sum, Linear},
    model::*,
    ranges::Ranges,
    wire::{eq, num, scale, Wire},
    Result,
};
use jolt_field::Zero;
use qwen3_akita::E;
pub struct Exact {
    pub beta: Vec<E>,
    pub col: Vec<E>,
    pub coarse: Vec<E>,
    pub time: Vec<E>,
}
pub fn factored(io: &mut Wire, rows: usize, cols: usize) -> Vec<E> {
    let v = io.draw(rows + cols);
    let (a, b) = v.split_at(rows);
    a.iter()
        .flat_map(|x| b.iter().map(move |y| *x * *y))
        .collect()
}
impl Exact {
    pub fn read(
        io: &mut Wire,
        f: &mut Linear,
        r: &Registration,
        a: &Advice,
        w: &Ranges,
    ) -> Result<Self> {
        let tags = factored(io, 512, T);
        let row = io.draw(T);
        let u = io.coin();
        let cross = io.field()?;
        let z = io.coin();
        let mut gate = cross * z;
        let mut cur = 0;
        for (t, s) in a.screens.iter().enumerate().take(a.end).skip(a.first) {
            for &(_, score) in &s.entries {
                gate += scale(tags[cur], score);
                cur += 1
            }
            let b = z + num(s.step);
            gate += row[t] * u * (num(s.error) - scale(b * b, s.norm));
        }
        let (point, v) = io.reduce(gate, 22, 2)?;
        let x = io.field()?;
        let y = io.field()?;
        check(x * y == v, "joined shortlist")?;
        let rho = io.draw(2);
        let mut col = eq(&point[..12]);
        col.truncate(H);
        let weights = eq(&point[12..]);
        let mut beta = vec![E::zero(); EMB * K];
        let mut gain = vec![E::zero(); T];
        let mut query = gain.clone();
        let mut time = gain.clone();
        let mut coarse: Vec<E> = (0..V)
            .map(|j| w.plane[OUT + j / K] * w.lane[1][j % K])
            .collect();
        let mass = sum(&coarse);
        let cost = coarse
            .iter()
            .zip(&r.radius)
            .fold(E::zero(), |sum, (&p, &m)| sum + scale(p, m));
        f.goal += rho[0] * x + rho[1] * y;
        cur = 0;
        for t in a.first..a.end {
            let s = &a.screens[t];
            let b = u * row[t] * rho[1];
            gain[t] = weights[t] * (rho[0] + b);
            query[t] = weights[t] * (rho[0] * z - b * (z + num(2 * s.step)));
            time[t] = -w.time[1][t];
            let mut listed = E::zero();
            for &(j, _) in &s.entries {
                listed += coarse[j];
                beta[j] += weights[t] * tags[cur] * rho[1];
                cur += 1;
            }
            f.goal += time[t]
                * (scale(mass, s.cut.div_euclid(s.step)) - scale(cost, s.e) + scale(listed, RAD));
        }
        let gained: Vec<_> = col
            .iter()
            .zip(&r.gain)
            .map(|(&x, &v)| scale(x, v))
            .collect();
        f.height(a, ST - 1, &gain, &gained);
        for (j, k) in col.as_chunks::<K>().0.iter().enumerate() {
            f.rank(COARSE + j, query.clone(), k.to_vec())
        }
        coarse.resize(EMB * K, E::zero());
        Ok(Self {
            beta,
            col,
            coarse,
            time,
        })
    }
}
