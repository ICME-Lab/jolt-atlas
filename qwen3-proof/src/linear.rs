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
    pub fn state(&mut self, p: &Advice, s: usize, a: &[E], b: &[E], lo: Option<E>) {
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
        if let Some(x) = lo {
            self.goal -= x
        } else {
            self.rank(LO + s, a.to_vec(), b.to_vec());
        }
    }
    pub fn prescribed(&mut self, io: &mut Wire, p: &Advice) {
        // At a failed predecessor test the public sparse vector provides a
        // witness with a strictly positive score. Its exact advantage is linear.
        let tags = io.device.then(|| io.draw(p.dirs.len()));
        for (i, row) in p.dirs.iter().enumerate() {
            if row.jumps.is_empty() {
                continue;
            }
            let tag = tags.as_ref().map_or_else(|| io.coin(), |tags| tags[i]);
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
        let col = if io.vectors {
            io.draw(K)
        } else {
            eq(&io.draw(10))
        };
        time[p.shape.live - k..p.shape.live].copy_from_slice(&io.draw(k));
        for (x, &a) in p
            .final_h
            .as_chunks::<K>()
            .0
            .iter()
            .zip(&time[p.shape.live - k..])
        {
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
        w: Option<&[Tile]>,
        ids: &[usize],
    ) -> Result<Query> {
        let last = batch::streamed(io, ids.len(), p.shape.vars(), self.goal, |i| {
            let id = ids[i];
            let w = w.unwrap();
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
        })?;
        let b = eq(&last.point[..10]);
        let a = eq(&last.point[10..]);
        let values = ids
            .par_iter()
            .enumerate()
            .map(|(i, &id)| {
                let [v, g] = last.values[i];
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
                        .as_chunks::<8>()
                        .0
                        .iter()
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
        for (t, slot) in a.iter_mut().enumerate() {
            fwd += self.key[t];
            if t < n / 2 {
                *slot = self.query[t] * rev + self.diagonal[t];
                rev += self.key[n - 1 - t]
            } else {
                *slot = self.query[t] * fwd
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

// The low residue has no early commitment in this route. On the
// Boolean grid it is defined by the physical prefix and the bound H,U.
// Its only remaining reads leave this function at one common point.
pub struct Prefix {
    pub p: Vec<E>,
    pub c: Vec<E>,
    pub lo: Vec<E>,
}
impl Linear {
    pub fn prefix(
        &mut self,
        io: &mut Wire,
        c: &Constants,
        p: &Advice,
        w: Option<&[Tile]>,
    ) -> Result<Prefix> {
        use crate::wire::num;
        let live = p.shape.live;
        let n = p.shape.n;
        let limit = live * K;
        let lo: Vec<_> = (LO..Y)
            .map(|id| std::mem::take(&mut self.planes[id]))
            .collect();
        let q = io.field(if let Some(w) = w {
            (0..STAGES)
                .into_par_iter()
                .map(|s| {
                    let vals: Vec<_> = w[LO + s][..limit]
                        .iter()
                        .map(|&v| i32::from(v) + 32768)
                        .collect();
                    lo[s].rank.iter().fold(E::zero(), |sum, (t, b)| {
                        sum + dot(&crate::matrix::transpose_sum(&vals, &t[..live]), b)
                    }) + lo[s]
                        .sparse
                        .iter()
                        .fold(E::zero(), |sum, &(j, z)| sum + scale(z, i64::from(vals[j])))
                })
                .reduce(E::zero, |x, y| x + y)
        } else {
            E::zero()
        })?;
        self.goal -= q;
        check(
            lo.iter()
                .all(|z| z.rope.is_empty() && z.rank.iter().all(|(r, _)| r.len() == n)),
            "prefix read layout",
        )?;
        // A and B are sampled strictly after q.
        let tags = io.draw(2 * STAGES * live);
        let mut target = q;
        for (z, row) in tags.as_chunks::<2>().0.iter().zip(&p.dirs) {
            target += scale(z[0], row.norm) + scale(z[1], row.cross);
        }
        let last = batch::streamed(io, 2 * STAGES, p.shape.vars(), target, |id| {
            let w = w.unwrap();
            let s = id / 2;
            let mut data = vec![[E::zero(); 2]; n * K];
            let lhs = id % 2 == 0;
            let weights = if lhs {
                lo[s].dense(c, p.shape, LO + s)
            } else {
                vec![]
            };
            for t in 0..live {
                let i = (s * live + t) * 2;
                let a = tags[i];
                let b = tags[i + 1];
                let d = p.dir(s, t).p;
                for j in t * K..t * K + K {
                    let h = i64::from(w[H + s][j]);
                    data[j] = if lhs {
                        [
                            num(i64::from(w[LO + s][j]) + 32768),
                            weights[j] + scale(b, h),
                        ]
                    } else {
                        let u = i64::from(w[U + s][j]) + 32768;
                        [num(h), scale(a, h) + scale(b, d.c * u - d.d / 2)]
                    };
                }
            }
            if !lhs {
                for &(j, v) in &p.extra[U + s] {
                    let t = j / K;
                    data[j][1] += scale(tags[(s * live + t) * 2 + 1], p.dir(s, t).p.c * v)
                }
            }
            data
        })?;
        let time = masked(&last.point[10..], live);
        let col = eq(&last.point[..10]);
        let mut ends = vec![];
        let checks = io.draw(3 * STAGES);
        for s in 0..STAGES {
            let [x, y] = last.values[2 * s];
            let [h, z] = last.values[2 * s + 1];
            ends.push(x);
            let u = checks[3 * s];
            let v = checks[3 * s + 1];
            let r = checks[3 * s + 2];
            self.goal += u * (y - lo[s].eval(c, LO + s, &time, &col)) + v * h + r * z;
            let mut a = vec![E::zero(); n];
            let mut b = a.clone();
            for t in 0..live {
                let i = (s * live + t) * 2;
                let d = p.dir(s, t).p;
                a[t] = time[t] * (u * tags[i + 1] + v + r * tags[i]);
                b[t] = scale(time[t] * r * tags[i + 1], d.c);
                self.goal += scale(time[t] * r * tags[i + 1], d.d / 2);
            }
            self.rank(H + s, a, col.clone());
            self.rank(U + s, b, col.clone());
        }
        Ok(Prefix {
            p: time,
            c: col,
            lo: ends,
        })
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
            for (k, slot) in y.iter_mut().enumerate().take(t + 1) {
                let w = if t >= n / 2 {
                    a.query[t] * a.key[k]
                } else if k == t {
                    a.diagonal[t]
                } else {
                    a.query[t] * a.key[n - 1 - k]
                };
                u += w;
                *slot += w * x[t];
            }
            assert_eq!(u, z)
        }
        assert_eq!(y, a.suffix(&x))
    }
}
