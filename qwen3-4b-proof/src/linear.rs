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
#[derive(Default)]
struct Plane {
    rank: Vec<(Vec<E>, Vec<E>)>,
    sparse: Vec<(usize, E)>,
    rope: Vec<(usize, Vec<E>, Vec<E>)>,
}
pub struct Linear {
    pub goal: E,
    planes: Vec<Plane>,
}
impl Linear {
    pub fn start() -> Self {
        Self {
            goal: E::zero(),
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
    pub fn rope(&mut self, p: usize, side: usize, t: Vec<E>, k: Vec<E>) {
        self.planes[p].rope.push((side, t, k));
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
                for (side, t, k) in u.rope {
                    let mut a = [E::zero(); 64];
                    for (j, &z) in k.iter().enumerate() {
                        a[j % 64] += z * col[j]
                    }
                    for (j, &v) in t.iter().enumerate() {
                        let mut b = E::zero();
                        for (x, &z) in a.iter().enumerate() {
                            b += scale(z, r.phase[(side * T + j) * 64 + x])
                        }
                        acc += b * v * time[j];
                    }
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
