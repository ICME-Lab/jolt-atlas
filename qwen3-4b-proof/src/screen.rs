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
    pub beta: Vec<(usize, E)>,
    pub col: Vec<E>,
    pub time: Vec<E>,
}
impl Exact {
    pub fn read(
        io: &mut Wire,
        f: &mut Linear,
        r: &Registration,
        a: &Advice,
        w: &Ranges,
    ) -> Result<Self> {
        let v = io.draw(512 + T);
        let tag = |j: usize| v[j / T] * v[512 + j % T];
        let row = io.draw(T);
        let u = io.coin();
        let cross = io.field()?;
        let z = io.coin();
        let mut gate = cross * z;
        let mut cur = 0;
        for (t, s) in a.screens.iter().enumerate().take(a.end).skip(a.first) {
            for &(_, score) in &s.entries {
                gate += scale(tag(cur), score);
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
        let mut beta = Vec::with_capacity(cur);
        let mut gain = vec![E::zero(); T];
        let mut query = gain.clone();
        let mut time = gain.clone();
        let coarse = |j: usize| w.plane[OUT + j / K] * w.lane[1][j % K];
        let mut mass = E::zero();
        let mut cost = E::zero();
        for (i, part) in r.radius[..V].chunks(K).enumerate() {
            let v = w.plane[OUT + i];
            let lane = &w.lane[1][..part.len()];
            mass += v * sum(lane);
            cost += v * lane
                .iter()
                .zip(part)
                .fold(E::zero(), |s, (&u, &m)| s + scale(u, m));
        }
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
                listed += coarse(j);
                beta.push((j, weights[t] * tag(cur) * rho[1]));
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
        Ok(Self { beta, col, time })
    }
}
