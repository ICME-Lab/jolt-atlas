//! F4378-F4389. Hold linear terms through the active-product rounds
//! and the Value terms through the four-source column reduction.
use crate::{
    lead::Advice,
    linear::{scaled, Linear},
    lookup::Lookup,
    model::*,
    prefix::Prefix,
    ranges::Ranges,
    screen::Exact,
    wire::{dot, eq, scale, Wire},
    Result,
};
use jolt_field::Zero;
use qwen3_akita::{Query, E};

const NF: usize = 19 * L;
const SEG: usize = 4096;
pub struct Reads<'a> {
    pub model: &'a Registration,
    pub advice: &'a Advice,
    pub words: &'a Ranges,
    pub prefix: &'a Prefix,
    pub exact: &'a Exact,
    pub lookup: &'a Lookup,
}
fn add(v: &mut [E], w: &[E], tag: E) {
    for (x, &y) in v.iter_mut().zip(w) {
        *x += tag * y
    }
}
impl Reads<'_> {
    pub fn check(self, io: &mut Wire, f: &mut Linear) -> Result<Vec<Query>> {
        let Self {
            model: r,
            advice: a,
            words: w,
            prefix: p,
            exact: e,
            lookup: o,
        } = self;
        let total = io.field()?;
        f.goal -= total;
        let (row, t) = io.reduce(total, 9, 3)?;
        let (active, c) = io.reduce(t, 10, 2)?;
        let d = io.field()?;
        let lambda = io.coin();
        let (col, goal) = io.reduce(c + lambda * d, 21, 2)?;
        let weights = io.take(4)?;
        let gamma = io.coin();
        f.goal += gamma * goal;
        let lane = eq(&col[..9]);
        let high = eq(&col[9..]);
        let ar = eq(&row);
        let mask = eq(&active);
        let mut logical = weights.clone();
        for &(k, delta) in &r.edits {
            let tile = k / TILE;
            logical[tile / SEG] += scale(ar[k / K % K] * lane[k % K] * high[tile % SEG], delta);
        }
        let at = |tile: usize| gamma * logical[tile / SEG] * high[tile % SEG];
        let read = |dst: &mut [E], left: usize, tag: E| {
            for (k, z) in dst.as_chunks_mut::<K>().0.iter_mut().enumerate() {
                add(z, &lane, tag * at(left + k))
            }
        };
        let known = |src: &[E]| {
            src.as_chunks::<K>()
                .0
                .iter()
                .map(|v| dot(v, &lane))
                .collect::<Vec<_>>()
        };
        let fixed = |data: &[E], left: usize, tag: E| -> E {
            data.iter()
                .enumerate()
                .fold(E::zero(), |s, (k, &v)| s + at(left + k) * v)
                * tag
        };
        let last = mask[1023];
        let exact = known(&e.col);
        let prefix = known(&p.channel);
        let mut coarse = vec![E::zero(); H];
        for b in 0..EMB {
            let beta = |v: &[E]| last * dot(&v[b * K..][..K], &ar);
            read(&mut coarse, 5 * b, beta(&e.coarse));
            f.goal -= fixed(&exact, 5 * b, beta(&e.beta)) + fixed(&prefix, 5 * b, beta(&o.input));
        }
        for (i, col) in coarse.as_chunks::<K>().0.iter().enumerate() {
            f.rank(COARSE + i, e.time.clone(), col.to_vec());
        }
        let q = dot(&ar, &w.lane[1]) * last;
        for l in 0..L {
            let base = MD + l * STRIP;
            let mut inputs = vec![E::zero(); H];
            for k in 0..12 {
                read(&mut inputs, base + 5 * k, w.plane[REM + 12 * l + k] * q);
            }
            f.height(a, 2 * l, &w.time[1], &inputs);
            // Exactly one layer crosses a slab. Keep time factors distinct.
            let mut b = l * 19;
            while b < (l + 1) * 19 {
                let end = if b < 512 {
                    512.min((l + 1) * 19)
                } else {
                    (l + 1) * 19
                };
                let mut gate = vec![E::zero(); H];
                let mut up = gate.clone();
                for (j, &z) in mask.iter().enumerate().take(end).skip(b) {
                    let beta = &o.gates[j].beta;
                    let i = base + 5 * (j % 19);
                    read(&mut gate, i + GM, last * dot(&ar, &beta[0]));
                    read(&mut up, i + UM, z * d * dot(&ar, &beta[1]));
                    f.goal -= fixed(&prefix, i + DM, z * lambda);
                }
                f.height(a, 2 * l + 1, &o.gates[b].time[0], &gate);
                f.height(a, 2 * l + 1, &o.gates[b].time[1], &up);
                b = end;
            }
            for j in 0..8 {
                let h = l * 8 + j;
                let z = mask[NF + h];
                f.goal -= fixed(&prefix, base + OM + 5 * j, z * lambda);
                let v = scale(
                    gamma * high[SEG - 1] * lane[K - 1] * z * d,
                    1 << r.exp[l * 48 + 40 + j],
                );
                for k in 0..4 {
                    let mut channel = vec![E::zero(); K];
                    let start = j % 4 * 128;
                    channel[start..start + 128].copy_from_slice(&ar[k * 128..k * 128 + 128]);
                    f.rank(
                        Y + 12 * l + 10 + j / 4,
                        scaled(&o.value[h * 4 + k], v),
                        channel,
                    );
                }
            }
        }
        let mut point = col[..9].to_vec();
        point.extend(row);
        point.extend_from_slice(&col[9..]);
        Ok(weights
            .into_iter()
            .map(|v| Query {
                point: point.clone(),
                values: vec![v],
            })
            .collect())
    }
}
