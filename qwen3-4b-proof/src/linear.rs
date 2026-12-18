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
struct Band {
    offset: usize,
    channel: Vec<E>,
    weights: [(usize, E); 2],
}
#[derive(Default)]
struct Plane {
    rank: Vec<(Vec<E>, Vec<E>)>,
    sparse: Vec<(usize, E)>,
    rope: Vec<(usize, Vec<E>)>,
    bands: Vec<Band>,
}
pub struct Linear {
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
    pub fn rope(&mut self, p: usize, profile: usize, k: Vec<E>) {
        self.planes[p].rope.push((profile, k));
    }
    pub fn profile(&mut self, time: Vec<E>) -> usize {
        assert_eq!(time.len(), T);
        self.profiles.push(time);
        self.profiles.len() - 1
    }
    pub fn band(&mut self, p: usize, offset: usize, channel: &[E], weights: [(usize, E); 2]) {
        self.planes[p].bands.push(Band {
            offset,
            channel: channel.to_vec(),
            weights,
        });
    }
    pub fn height(&mut self, a: &Advice, s: usize, t: &[E], c: &[E]) {
        assert_eq!(c.len(), H);
        for (j, &v) in t.iter().enumerate() {
            for (k, d) in a.dir(s, j).edits() {
                self.goal -= scale(v * c[k], d)
            }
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
                for (index, k) in u.rope {
                    let mut a = [E::zero(); 64];
                    for (i, &v) in k.iter().enumerate() {
                        a[i % 64] += v * col[i];
                    }
                    acc += dot(&a, &phases[index]);
                }
                for band in u.bands {
                    let [(i, x), (j, y)] = band.weights;
                    acc += (x * shared[i] + y * shared[j])
                        * dot(&band.channel, &col[band.offset..][..band.channel.len()]);
                }
                acc * tag
            })
            .reduce(E::zero, |x, y| x + y);
        check(target == weight * value, "signed trace product")?;
        Ok(Query {
            point,
            values: vec![value],
        })
    }
}
