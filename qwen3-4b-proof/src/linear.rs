//! Reduce linear reads of the signed early commitment. Use the logical
//! coordinates at each call and transpose the bias or sparse edit here.
use crate::{
    check,
    lead::Advice,
    model::*,
    wire::{dot, eq, scale, Wire},
    Result,
};
use jolt_field::Zero;
use qwen3_akita::{Query, E};
use rayon::prelude::*;
pub fn scaled(a: &[E], b: E) -> Vec<E> {
    a.iter().map(|&x| b * x).collect()
}
pub fn sum(a: &[E]) -> E {
    a.iter().fold(E::zero(), |s, &x| s + x)
}
// F5506. Only a four-entry vector varies between planes on a grid.
struct Grid {
    time: Vec<E>,
    lane: Vec<E>,
    bias: [E; 4],
    terms: Vec<(usize, [E; 4])>,
}
impl Grid {
    fn evaluate(&self, time: &[E], col: &[E], plane: &[E]) -> E {
        let mut tag = [E::zero(); 4];
        for &(p, q) in &self.terms {
            for (t, x) in tag.iter_mut().zip(q) {
                *t += plane[p] * x;
            }
        }
        let part: [E; 4] =
            std::array::from_fn(|i| dot(&self.lane[i * 128..][..128], &col[i * 128..][..128]));
        dot(&self.time, time) * dot(&part, &tag)
    }
}
struct Band {
    src: (usize, usize),
    dst: usize,
    weights: [(usize, E); 2],
}
#[derive(Default)]
struct Plane {
    rank: Vec<(Vec<E>, Vec<E>)>,
    sparse: Vec<(usize, E)>,
    bands: Vec<Band>,
}
pub struct Linear {
    grids: Vec<Grid>,
    pub rotary_tags: Vec<[[E; 4]; 2]>,
    pub rotary_lanes: [Vec<E>; 2],
    pub band_lanes: [Vec<E>; 2],
    pub goal: E,
    planes: Vec<Plane>,
    profiles: Vec<Vec<E>>,
    pub rotary: [Vec<E>; 2],
}
impl Linear {
    pub fn start() -> Self {
        Self {
            goal: E::zero(),
            profiles: vec![],
            grids: vec![],
            rotary_tags: vec![],
            rotary_lanes: Default::default(),
            band_lanes: Default::default(),
            rotary: Default::default(),
            planes: (0..2048).map(|_| Plane::default()).collect(),
        }
    }
    pub fn rank(&mut self, p: usize, t: Vec<E>, k: Vec<E>) {
        assert_eq!((t.len(), k.len()), (T, K));
        self.planes[p].rank.push((t, k));
    }
    pub fn word(&mut self, p: usize, t: Vec<E>, k: Vec<E>) {
        self.goal -= scale(sum(&t) * sum(&k), BASE / 2);
        self.rank(p, t, k);
    }
    pub fn sparse(&mut self, p: usize, i: usize, x: E) {
        self.planes[p].sparse.push((i, x));
    }
    pub fn grid(&mut self, t: &[E], k: &[E]) -> usize {
        assert_eq!((t.len(), k.len()), (T, K));
        let b = scale(sum(t), BASE / 2);
        let bias = std::array::from_fn(|i| b * sum(&k[i * 128..][..128]));
        self.grids.push(Grid {
            time: t.to_vec(),
            lane: k.to_vec(),
            bias,
            terms: vec![],
        });
        self.grids.len() - 1
    }
    pub fn signed(&mut self, g: usize, p: usize, v: [E; 4]) {
        self.grids[g].terms.push((p, v));
    }
    pub fn unsigned(&mut self, g: usize, p: usize, v: [E; 4]) {
        self.goal -= dot(&self.grids[g].bias, &v);
        self.signed(g, p, v);
    }
    pub fn tiled_height(&mut self, a: &Advice, g: usize, s: usize, w: [E; 5]) {
        let grid = &self.grids[g];
        for &(j, k, d) in &a.edits[s] {
            self.goal -= scale(w[k / K] * grid.time[j] * grid.lane[k % K], d);
        }
        for (i, v) in w.into_iter().enumerate() {
            self.signed(g, 5 * s + i, [v; 4]);
        }
    }
    pub fn profile(&mut self, time: Vec<E>) -> usize {
        assert_eq!(time.len(), T);
        self.profiles.push(time);
        self.profiles.len() - 1
    }
    pub fn band(&mut self, p: usize, dst: usize, src: (usize, usize), weights: [(usize, E); 2]) {
        self.planes[p].bands.push(Band { dst, src, weights });
    }
    pub fn height(&mut self, a: &Advice, s: usize, t: &[E], c: &[E]) {
        assert_eq!(c.len(), H);
        for &(j, k, d) in &a.edits[s] {
            self.goal -= scale(t[j] * c[k], d)
        }
        for (i, k) in c.as_chunks::<K>().0.iter().enumerate() {
            self.rank(5 * s + i, t.to_vec(), k.to_vec())
        }
    }
    pub fn finish(self, io: &mut Wire, r: &Registration) -> Result<Query> {
        let (point, target) = io.reduce(self.goal, 30, 2)?;
        let value = io.field()?;
        let col = eq(&point[..9]);
        let time = eq(&point[9..19]);
        let plane = eq(&point[19..]);
        // F5499. Independent of layer, head and partner. Only the side
        // and the slab time profile select the registered projection.
        let mut phases = [[E::zero(); 64]; 4];
        for (idx, v) in phases.iter_mut().enumerate() {
            for (j, (&x, &w)) in self.rotary[idx / 2].iter().zip(&time).enumerate() {
                let t = x * w;
                for (a, &c) in v.iter_mut().zip(&r.phase[((idx % 2) * T + j) * 64..][..64]) {
                    *a += scale(t, c);
                }
            }
        }
        let shared: Vec<_> = self.profiles.iter().map(|x| dot(x, &time)).collect();
        let grids = self
            .grids
            .par_iter()
            .map(|g| g.evaluate(&time, &col, &plane))
            .reduce(E::zero, |a, b| a + b);
        // Q and K have different gain profiles. Each is common to
        // every tile in that family at the same layer.
        let rotary = (0..2 * L)
            .into_par_iter()
            .map(|i| {
                let l = i / 2;
                let mut labels = [[E::zero(); 4]; 2];
                for b in if i % 2 == 0 { 0..8 } else { 8..10 } {
                    let v = plane[Y + 12 * l + b];
                    for (label, tag) in labels.iter_mut().zip(self.rotary_tags[10 * l + b]) {
                        for (a, z) in label.iter_mut().zip(tag) {
                            *a += z * v;
                        }
                    }
                }
                let head = &r.head[128 * i..];
                let mut value = E::zero();
                for (k, &v) in col.iter().enumerate() {
                    let j = k % 64;
                    let mut x = E::zero();
                    for (a, label) in labels.iter().enumerate() {
                        let lane = &self.rotary_lanes[a];
                        let h = lane[k ^ 64] * phases[2 * a + 1][j];
                        x += label[k / 128]
                            * (lane[k] * phases[2 * a][j] + if k & 64 == 0 { h } else { -h });
                    }
                    value += scale(v * x, head[k % 128]);
                }
                value
            })
            .reduce(E::zero, |x, y| x + y);
        let bands: [[[E; 4]; 4]; 2] = std::array::from_fn(|b| {
            std::array::from_fn(|j| {
                std::array::from_fn(|k| {
                    dot(
                        &self.band_lanes[b][128 * j..][..128],
                        &col[128 * k..][..128],
                    )
                })
            })
        });
        let weight = self
            .planes
            .into_par_iter()
            .zip(plane)
            .map(|(u, tag)| {
                let mut acc = E::zero();
                for (t, k) in u.rank {
                    acc += dot(&t, &time) * dot(&k, &col)
                }
                for (i, v) in u.sparse {
                    acc += time[i / K] * col[i % K] * v
                }
                for band in u.bands {
                    let [(i, x), (j, y)] = band.weights;
                    acc +=
                        (x * shared[i] + y * shared[j]) * bands[band.src.0][band.src.1][band.dst];
                }
                acc * tag
            })
            .reduce(E::zero, |x, y| x + y);
        check(
            target == (weight + grids + rotary) * value,
            "signed trace product",
        )?;
        Ok(Query {
            point,
            values: vec![value],
        })
    }
}
