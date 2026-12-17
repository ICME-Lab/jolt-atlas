//! Reduce all trace reads to one native opening. Factor public coefficients
//! by token and coordinate. Only RoPE uses a public 64-wide phase table.
use crate::{
    batch, check,
    model::*,
    pcs::{Query, E},
    trace::*,
    wire::{dot, eq, scale, Wire},
    Result,
};
use jolt_field::Zero;
use rayon::prelude::*;

#[derive(Default)]
struct Coeff {
    rank: Vec<(Vec<E>, Vec<E>)>,
    rope: Vec<(Vec<E>, Vec<E>)>,
    sparse: Vec<(usize, E)>,
}
pub struct Linear {
    pub goal: E,
    planes: Vec<Coeff>,
}

pub fn scaled(x: &[E], z: E) -> Vec<E> {
    x.iter().map(|&v| z * v).collect()
}
pub fn sum(x: &[E]) -> E {
    x.iter().copied().fold(E::zero(), |a, b| a + b)
}
pub fn masked(p: &[E], live: usize) -> Vec<E> {
    let mut x = eq(p);
    x[live..].fill(E::zero());
    x
}

impl Default for Linear {
    fn default() -> Self {
        Self {
            goal: E::zero(),
            planes: (0..PLANES).map(|_| Coeff::default()).collect(),
        }
    }
}
impl Linear {
    pub fn rank(&mut self, id: usize, time: Vec<E>, col: Vec<E>) {
        assert_eq!(col.len(), K);
        self.planes[id].rank.push((time, col));
    }
    pub fn rope(&mut self, id: usize, time: Vec<E>, col: Vec<E>) {
        self.planes[id].rope.push((time, col));
    }
    pub fn sparse(&mut self, id: usize, index: usize, v: E) {
        self.planes[id].sparse.push((index, v))
    }
    /// Add sum a[t] b[i] X[s,t,i] on the right of the running equality.
    pub fn state(&mut self, p: &Advice, s: usize, a: &[E], b: &[E]) {
        let mut h = vec![E::zero(); p.shape.n];
        let mut u = h.clone();
        let mut bias = E::zero();
        for t in 0..p.shape.live {
            let d = p.dir(s, t).p;
            h[t] = scale(a[t], d.d);
            u[t] = scale(a[t], d.c);
            bias += scale(a[t], d.d / 2)
        }
        self.goal += bias * sum(b);
        self.rank(H + s, h, b.to_vec());
        self.rank(U + s, u, b.to_vec());
        self.rank(LO + s, a.to_vec(), b.to_vec());
    }
    pub fn prescribed(&mut self, io: &mut Wire, p: &Advice) {
        // At a failed predecessor test the public sparse vector provides a
        // witness with a strictly positive score. Its exact advantage is linear.
        for (i, row) in p.dirs.iter().enumerate() {
            if row.jumps.is_empty() {
                continue;
            }
            let tag = io.coin();
            let (s, t) = (i / p.shape.live, i % p.shape.live);
            self.goal += scale(tag, row.improvement);
            for &(j, v) in &row.jumps {
                let idx = t * K + j;
                self.sparse(H + s, idx, scale(tag, 2 * v * (row.p.d - row.p.a)));
                self.sparse(U + s, idx, scale(tag, 2 * v * row.p.c));
                self.sparse(LO + s, idx, scale(tag, 2 * v));
                self.goal += scale(tag, 2 * v * (row.p.d / 2) + row.p.a * v * v);
            }
        }
        let k = p.final_h.len() / K;
        let mut time = vec![E::zero(); p.shape.n];
        let col = eq(&io.draw(10));
        time[p.shape.live - k..p.shape.live].copy_from_slice(&io.draw(k));
        for (x, &a) in p.final_h.chunks_exact(K).zip(&time[p.shape.live - k..]) {
            self.goal += a * x
                .iter()
                .zip(&col)
                .fold(E::zero(), |z, (&v, &b)| z + scale(b, i64::from(v)));
        }
        self.rank(H + STAGES - 1, time, col)
    }

    pub fn finish(
        &self,
        io: &mut Wire,
        c: &Constants,
        p: &Advice,
        w: Option<&[Vec<i16>]>,
    ) -> Result<Query> {
        let mut pairs = vec![];
        if let Some(w) = w {
            pairs = (0..PLANES)
                .into_par_iter()
                .map(|id| {
                    let cov = self.planes[id].dense(c, p.shape, id);
                    let mut row: Vec<_> = w[id]
                        .iter()
                        .zip(cov)
                        .map(|(&v, b)| [crate::wire::num(i64::from(v) + center(id)), b])
                        .collect();
                    for &(i, d) in &p.extra[id] {
                        row[i][0] += crate::wire::num(d)
                    }
                    row
                })
                .collect();
        }
        let last = batch::reduce::<2>(io, PLANES, p.shape.vars(), self.goal, pairs)?;
        let b = eq(&last.point[..10]);
        let a = eq(&last.point[10..]);
        let values = (0..PLANES)
            .into_par_iter()
            .map(|id| {
                let [v, g] = last.values[id];
                check(
                    self.planes[id].eval(c, id, &a, &b) == g,
                    "trace coefficient",
                )?;
                let mut z = v - crate::wire::num(center(id));
                for &(i, d) in &p.extra[id] {
                    z -= scale(a[i / K] * b[i % K], d)
                }
                Ok(z)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Query {
            point: last.point,
            values,
        })
    }
}

fn gains(c: &Constants, id: usize) -> &[i16] {
    let j = id - Y;
    &c.heads[(j / 4 * 2 + usize::from(j % 4 == 2)) * 128..][..128]
}

impl Coeff {
    fn dense(&self, c: &Constants, shape: Shape, id: usize) -> Vec<E> {
        let mut v = vec![E::zero(); shape.size()];
        for (a, b) in &self.rank {
            let heads = a.len() / shape.n;
            assert!(matches!(heads, 1 | 8));
            let width = K / heads;
            for (i, dst) in v.chunks_exact_mut(width).enumerate() {
                if a[i].is_zero() {
                    continue;
                }
                for (z, &x) in dst.iter_mut().zip(&b[(i % heads) * width..]) {
                    *z += a[i] * x
                }
            }
        }
        for (a, b) in &self.rope {
            let g = gains(c, id);
            for t in 0..shape.live {
                let phase = &c.phases[128 * t..];
                for (j, z) in v[t * K..][..K].iter_mut().enumerate() {
                    let u = scale(b[j], i64::from(phase[j % 64]));
                    let x = scale(b[j ^ 64], i64::from(phase[j % 64 + 64]));
                    *z += a[t]
                        * scale(
                            if j & 64 == 0 { u + x } else { u - x },
                            i64::from(g[j % 128]),
                        );
                }
            }
        }
        for &(i, x) in &self.sparse {
            v[i] += x
        }
        v
    }
    fn eval(&self, c: &Constants, id: usize, r: &[E], q: &[E]) -> E {
        let mut ans = E::zero();
        for (a, b) in &self.rank {
            if a.len() == r.len() {
                ans += dot(a, r) * dot(b, q)
            } else {
                for j in 0..8 {
                    let u = a
                        .chunks_exact(8)
                        .zip(r)
                        .fold(E::zero(), |s, (v, &z)| s + v[j] * z);
                    ans += u * dot(&b[128 * j..][..128], &q[128 * j..][..128]);
                }
            }
        }
        for (a, b) in &self.rope {
            let mut phase = [E::zero(); 128];
            for (t, (&x, &y)) in a.iter().zip(r).enumerate() {
                let z = x * y;
                if z.is_zero() {
                    continue;
                }
                for (u, &d) in phase.iter_mut().zip(&c.phases[128 * t..]) {
                    *u += scale(z, i64::from(d))
                }
            }
            let g = gains(c, id);
            for j in 0..K {
                let u = b[j] * phase[j % 64];
                let x = b[j ^ 64] * phase[j % 64 + 64];
                ans += q[j]
                    * scale(
                        if j & 64 == 0 { u + x } else { u - x },
                        i64::from(g[j % 128]),
                    );
            }
        }
        for &(i, x) in &self.sparse {
            ans += r[i / K] * q[i % K] * x
        }
        ans
    }
}

/// The long rows occupy the lower part of the original triangle. The
/// unused columns hold each complementary short row, minus its diagonal.
pub struct Causal {
    pub query: Vec<E>,
    pub key: Vec<E>,
    pub diagonal: Vec<E>,
}
impl Causal {
    pub fn empty(n: usize) -> Self {
        Self {
            query: vec![E::zero(); n],
            key: vec![E::zero(); n],
            diagonal: vec![E::zero(); n],
        }
    }
    pub fn row_sums(&self) -> Vec<E> {
        let n = self.key.len();
        let mut rev = E::zero();
        let mut fwd = E::zero();
        let mut a = vec![E::zero(); n];
        for t in 0..n {
            fwd += self.key[t];
            if t < n / 2 {
                a[t] = self.query[t] * rev + self.diagonal[t];
                rev += self.key[n - 1 - t]
            } else {
                a[t] = self.query[t] * fwd
            }
        }
        a
    }
    pub fn suffix(&self, weights: &[E]) -> Vec<E> {
        let n = self.key.len();
        let mut hi = E::zero();
        let mut lo = E::zero();
        let mut v = vec![E::zero(); n];
        for i in (0..n).rev() {
            let s = weights[i] * self.query[i];
            if i >= n / 2 {
                hi += s;
                v[i] = hi * self.key[i]
            } else {
                v[i] = hi * self.key[i] + lo * self.key[n - 1 - i] + weights[i] * self.diagonal[i];
                lo += s
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::num;
    #[test]
    fn reflected_triangle() {
        let n = 16;
        let a = Causal {
            query: (1..=16).map(num).collect(),
            key: (4..20).map(num).collect(),
            diagonal: (2..18).map(num).collect(),
        };
        let x: Vec<_> = (9..25).map(num).collect();
        let mut y = vec![E::zero(); n];
        for (t, &z) in a.row_sums().iter().enumerate() {
            let mut u = E::zero();
            for k in 0..=t {
                let w = if t >= n / 2 {
                    a.query[t] * a.key[k]
                } else if k == t {
                    a.diagonal[t]
                } else {
                    a.query[t] * a.key[n - 1 - k]
                };
                u += w;
                y[k] += w * x[t];
            }
            assert_eq!(u, z)
        }
        assert_eq!(y, a.suffix(&x))
    }
}
