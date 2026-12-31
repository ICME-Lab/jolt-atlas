//! One quadratic reduction for all discrete direction energies and cross
//! terms, rotary input energies and projected causal QK products.
use crate::{
    batch, check,
    forward::Trace,
    linear::{masked, Causal, Linear},
    model::*,
    pcs::E,
    trace::*,
    wire::{eq, num, scale, Wire},
    Result,
};
use jolt_field::Zero;
use rayon::prelude::*;

const INPUTS: usize = STAGES + 3 * L;
const COUNT: usize = INPUTS + 2 * L;

struct Products<'a> {
    p: &'a Advice,
    dirs: Vec<E>,
    heads: Vec<E>,
    scores: &'a [Causal],
}
impl Products<'_> {
    fn data(&self, id: usize, tr: &Trace) -> Vec<[E; 2]> {
        let n = self.p.shape.live;
        let mut v = vec![[E::zero(); 2]; self.p.shape.size()];
        if id < STAGES {
            let stage = &tr.stages[id];
            for t in 0..n {
                let d = stage.d[t];
                let q = (id * n + t) * 2;
                for (k, z) in v[t * K..][..K].iter_mut().enumerate() {
                    let j = t * K + k;
                    let h = i64::from(stage.h[j]);
                    *z = [
                        num(h),
                        scale(self.dirs[q], h) + scale(self.dirs[q + 1], stage.x[j] - d * h),
                    ];
                }
            }
        } else if id < INPUTS {
            let b = id - STAGES;
            let y = &tr.blocks[b / 3].y[b % 3];
            for (i, (&x, z)) in y.iter().zip(&mut v).enumerate() {
                *z = [
                    num(i64::from(x)),
                    scale(self.heads[b * 8 * n + i / 128], i64::from(x)),
                ]
            }
        } else {
            let b = id - INPUTS;
            let a = &tr.blocks[b / 2];
            for h in 0..8 {
                let s = &self.scores[b * 8 + h];
                let kv = (b % 2 * 4 + h / 2) * 128;
                let mut acc = [E::zero(); 128];
                let mut rev = [E::zero(); 128];
                let size = self.p.shape.n;
                for t in 0..n {
                    for (k, x) in acc.iter_mut().enumerate() {
                        let w = i64::from(a.rot[2][t * K + kv + k]);
                        *x += scale(s.key[t], w);
                        let j = t * K + h * 128 + k;
                        let y = if t < size / 2 {
                            let z = s.query[t] * rev[k] + scale(s.diagonal[t], w);
                            rev[k] += scale(s.key[size - 1 - t], w);
                            z
                        } else {
                            s.query[t] * *x
                        };
                        v[j] = [crate::wire::num(i64::from(a.rot[b % 2][j])), y];
                    }
                }
            }
        }
        v
    }
    fn terminal(&self, f: &mut Linear, last: &batch::Last<2>, a: &[E], b: &[E], tags: &[E]) {
        let n = self.p.shape.live;
        let head_sums: [E; 8] =
            std::array::from_fn(|h| b[h * 128..][..128].iter().fold(E::zero(), |x, &y| x + y));
        for (k, &[x, y]) in last.values.iter().enumerate() {
            let id = COUNT - last.values.len() + k;
            let u = tags[2 * k];
            let v = tags[2 * k + 1];
            f.goal += u * x + v * y;
            if id < STAGES {
                let mut h = vec![E::zero(); a.len()];
                let mut hi = h.clone();
                let mut lo = h.clone();
                for t in 0..n {
                    let q = (id * n + t) * 2;
                    let p = self.p.dir(id, t).p;
                    h[t] = a[t] * (u + v * self.dirs[q]);
                    lo[t] = a[t] * v * self.dirs[q + 1];
                    hi[t] = scale(lo[t], p.c);
                    f.goal += scale(lo[t], p.d / 2);
                }
                f.rank(id, h, b.to_vec());
                f.rank(U + id, hi, b.to_vec());
                f.rank(LO + id, lo, b.to_vec());
            } else if id < INPUTS {
                let k = id - STAGES;
                let mut t = vec![E::zero(); a.len() * 8];
                for j in 0..n * 8 {
                    t[j] = a[j / 8] * (u + v * self.heads[k * n * 8 + j]);
                }
                f.rank(Y + k / 3 * 4 + k % 3, t, b.to_vec())
            } else {
                let k = id - INPUTS;
                let mut q = vec![E::zero(); a.len() * 8];
                let mut keys = q.clone();
                for h in 0..8 {
                    let s = &self.scores[k * 8 + h];
                    let suffix = s.suffix(a);
                    for t in 0..n {
                        q[t * 8 + h] = u * a[t];
                        keys[t * 8 + (k % 2 * 4 + h / 2)] += v * suffix[t] * head_sums[h];
                    }
                }
                f.rank(ROT + k / 2 * 3 + k % 2, q, b.to_vec());
                // The low seven coordinates have the same interpolation
                // weights in every head. Use their unscaled values for K.
                let channel = eq(&last.point[..7]);
                f.rank(ROT + k / 2 * 3 + 2, keys, channel.repeat(8));
            }
        }
    }
}

/// The projected QK product is one summand of the outstanding equality.
/// Bind its share before sampling independent moment coefficients.
pub fn run(
    io: &mut Wire,
    f: &mut Linear,
    p: &Advice,
    tr: Option<&Trace>,
    scores: &[Causal],
    implicit: bool,
) -> Result<()> {
    check(scores.len() == 16 * L, "causal coefficient count")?;
    let n = p.shape.live;
    let causal = Products {
        p,
        dirs: vec![],
        heads: vec![],
        scores,
    };
    let q = io.field(if let Some(tr) = tr {
        (INPUTS..COUNT)
            .into_par_iter()
            .map(|i| {
                causal
                    .data(i, tr)
                    .into_iter()
                    .fold(E::zero(), |s, [a, b]| s + a * b)
            })
            .reduce(E::zero, |a, b| a + b)
    } else {
        E::zero()
    })?;
    f.goal -= q;
    let start = if implicit { STAGES } else { 0 };
    let u = io.draw(2 * (STAGES - start) * n);
    let heads = io.draw(3 * L * 8 * n);
    let products = Products {
        p,
        dirs: u,
        heads,
        scores,
    };
    let mut target = q;
    for (i, d) in p.dirs.iter().take(products.dirs.len() / 2).enumerate() {
        target += scale(products.dirs[2 * i], d.norm) + scale(products.dirs[2 * i + 1], d.cross);
    }
    for (r, &tag) in p.roots.iter().zip(&products.heads) {
        target += scale(tag, r.norm)
    }
    let last = batch::streamed(io, COUNT - start, p.shape.vars(), target, |id| {
        products.data(start + id, tr.unwrap())
    })?;
    let a = masked(&last.point[10..], n);
    let b = eq(&last.point[..10]);
    products.terminal(f, &last, &a, &b, &io.draw((COUNT - start) * 2));
    Ok(())
}
