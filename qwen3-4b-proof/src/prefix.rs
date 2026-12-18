//! F5482–F5485 with the 4B two-alphabet expression.
use crate::{
    check,
    lead::Advice,
    linear::{scaled, sum, Linear},
    model::*,
    ranges::Ranges,
    wire::{dot, eq, num, scale, Wire},
    Result,
};
use jolt_field::{Field, Zero};
use qwen3_akita::E;

pub struct Prefix {
    pub state: E,
    pub z: E,
    pub time: Vec<E>,
    pub channel: Vec<E>,
    pub level: Vec<E>,
    pub suffix: Vec<E>,
}
impl Prefix {
    pub fn read(io: &mut Wire, f: &mut Linear, a: &Advice, r: &Ranges) -> Result<Self> {
        let z = io.coin();
        let weights = io.draw(2 * ST * T);
        let (b, g) = weights.split_at(ST * T);
        let total = io.field()?;
        let (point, v) = io.reduce(total, 29, 2)?;
        let (state, y) = (io.field()?, io.field()?);
        check(state * y == v, "implicit prefix product")?;
        let rho = io.coin();
        let time = eq(&point[9..19]);
        let level = eq(&point[22..]);
        let mut q = point[..9].to_vec();
        q.extend_from_slice(&point[19..22]);
        let mut channel = eq(&q);
        channel.truncate(H);
        let mut suffix = level[..ST].to_vec();
        for i in (0..ST - 1).rev() {
            suffix[i] = suffix[i] + suffix[i + 1]
        }
        f.goal += rho * y - total;
        let mut bank = vec![vec![E::zero(); T]; 10];
        for (s, &level_weight) in level.iter().enumerate().take(ST) {
            let mut lambda = Vec::with_capacity(H);
            let mut add = E::zero();
            for i in 5 * s..5 * s + 5 {
                lambda.extend(scaled(
                    &r.lane[1],
                    r.plane[WIDE + i] + r.plane[WIDE + 365 + i],
                ));
                add += r.plane[WIDE + 365 + i];
            }
            let dc = dot(&lambda, &channel);
            let sc = sum(&lambda);
            let mut left = vec![E::zero(); T];
            let mut right = left.clone();
            let mut high = left.clone();
            for t in 0..T {
                let u = s * T + t;
                let d = &a.dirs[u];
                let w = level_weight * time[t];
                let l = r.time[1][t] * num(d.beta).inverse().ok_or("prefix scale")?;
                f.goal += b[u] * (num(d.cross) + scale(z, d.norm)) + scale(g[u], d.improve);
                f.goal -= scale(add * r.time[1][t], RAD - d.cap);
                f.goal -= l * (scale(sc, d.d / 2) + rho * w * dc);
                left[t] = -l * z;
                right[t] = rho * w * b[u];
                high[t] = scale(-l, d.alpha);
                if let Some(m) = d.bank {
                    for k in 0..5 {
                        let j = m / T * 5 + k;
                        let tag = r.plane[RBANK + j] * r.time[1][m % T];
                        f.goal -= scale(tag, BASE - 16);
                        bank[j][m % T] = tag
                            + scale(
                                high[t]
                                    * (r.plane[WIDE + 5 * s + k] + r.plane[WIDE + 365 + 5 * s + k]),
                                BASE,
                            );
                    }
                }
                for &(j, v) in &d.jumps {
                    let h = scale(g[u], 2 * v);
                    f.goal += scale(g[u], d.a * v * v) - rho * w * channel[j] * h;
                    let weight = h * (num(d.d - d.a) - z);
                    f.sparse(5 * s + j / K, t * K + j % K, weight);
                    for (k, delta) in d.edits() {
                        if k == j {
                            f.goal -= scale(weight, delta)
                        }
                    }
                }
            }
            f.height(a, s, &left, &lambda);
            f.height(a, s, &right, &channel);
            for (i, k) in lambda.as_chunks::<K>().0.iter().enumerate() {
                f.word(365 + 5 * s + i, high.clone(), k.to_vec());
            }
        }
        for (j, t) in bank.into_iter().enumerate() {
            f.word(BANK + j, t, r.lane[1].clone())
        }
        Ok(Self {
            state,
            z,
            time,
            channel,
            level,
            suffix,
        })
    }
    pub fn tail(&self, a: &Advice, f: &mut Linear, w: E) {
        for s in 0..ST {
            let t: Vec<_> = (0..T)
                .map(|t| w * self.level[s] * self.time[t] * (self.z - num(a.dir(s, t).d)))
                .collect();
            f.height(a, s, &t, &self.channel);
        }
    }
}
