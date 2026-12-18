//! F4378-F4389. Hold linear terms through the active-product rounds
//! and the Value terms through the four-source column reduction.
use crate::{
    lead::Advice,
    linear::Linear,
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
impl Reads<'_> {
    pub fn check(self, io: &mut Wire, f: &mut Linear) -> Result<Query> {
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
        let read = |dst: &mut [E; 5], left: usize, tag: E| {
            for (k, v) in dst.iter_mut().enumerate() {
                *v += tag * at(left + k);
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
        let project = |source: &[(usize, E)]| {
            let mut out = vec![E::zero(); EMB];
            for &(j, v) in source {
                out[j / K] += ar[j % K] * v;
            }
            out
        };
        let beta = project(&e.beta);
        let input = project(&o.input);
        let mut coarse = [E::zero(); 5];
        let q = dot(&ar, &w.lane[1]) * last;
        for b in 0..EMB {
            let n = K.min(V - b * K);
            let mass = if n == K {
                q
            } else {
                last * dot(&ar[..n], &w.lane[1][..n])
            };
            read(&mut coarse, 5 * b, mass * w.plane[OUT + b]);
            f.goal -= last * (fixed(&exact, 5 * b, beta[b]) + fixed(&prefix, 5 * b, input[b]));
        }
        let grid = f.grid(&e.time, &lane);
        for (i, v) in coarse.into_iter().enumerate() {
            f.signed(grid, COARSE + i, [v; 4]);
        }
        let rem = f.grid(&w.time[1], &lane);
        let slabs: Vec<_> = o
            .gates
            .iter()
            .map(|g| {
                let scaled: Vec<_> = g.time.iter().zip(&p.time).map(|(&a, &b)| a * b).collect();
                let x = dot(&ar, &g.col);
                (
                    f.grid(&g.time, &lane),
                    f.grid(&scaled, &lane),
                    last * x * g.beta[0],
                    d * x * g.beta[1],
                )
            })
            .collect();
        f.band_lanes[1] = ar.clone();
        for l in 0..L {
            let base = MD + l * STRIP;
            let mut inputs = [E::zero(); 5];
            for k in 0..12 {
                read(&mut inputs, base + 5 * k, w.plane[REM + 12 * l + k] * q);
            }
            f.tiled_height(a, rem, 2 * l, inputs);
            // Exactly one layer crosses a slab. Keep time factors distinct.
            let mut b = l * 19;
            while b < (l + 1) * 19 {
                let end = if b < 512 {
                    512.min((l + 1) * 19)
                } else {
                    (l + 1) * 19
                };
                let mut gate = [E::zero(); 5];
                let mut up = gate;
                let (first, second, g, u) = slabs[b / 512];
                for (j, &z) in mask.iter().enumerate().take(end).skip(b) {
                    let v = o.gates[j / 512].tiles[j % 512];
                    let i = base + 5 * (j % 19);
                    read(&mut gate, i + GM, v * g);
                    read(&mut up, i + UM, z * v * u * p.suffix[2 * l + 2]);
                    f.goal -= fixed(&prefix, i + DM, z * lambda);
                }
                f.tiled_height(a, first, 2 * l + 1, gate);
                f.tiled_height(a, second, 2 * l + 1, up);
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
                    let weights = o.heads[4 * h + k].value.map(|(i, w)| (i, w * v));
                    f.band(Y + 12 * l + 10 + j / 4, j % 4, (1, k), weights);
                }
            }
        }
        let mut point = col[..9].to_vec();
        point.extend(row);
        point.extend_from_slice(&col[9..]);
        Ok(Query {
            point,
            values: weights,
        })
    }
}
