//! The five occurrence slabs. Triangle and diagonal coefficients are
//! kept separate until the inclusive or strict suffix has been formed.
use crate::{
    column::Column,
    gkr::{fraction_tree, Poles},
    lead::Advice,
    linear::{scaled, sum, Linear},
    model::*,
    prefix::Prefix,
    ranges::mark,
    wire::{dot, eq, num, scale, Wire},
    Result,
};
use jolt_field::Zero;
use qwen3_akita::{Query, E};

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

pub struct Gate {
    pub time: [Vec<E>; 2],
    pub beta: [Vec<E>; 2],
}
pub struct ReadHead {
    pub slab: usize,
    pub key: E,
    pub diag: E,
    pub value: [(usize, E); 2],
}
pub struct Lookup {
    pub root: Vec<u8>,
    pub query: Query,
    pub gates: Vec<Gate>,
    pub triangle: Vec<Causal>,
    pub diag: Vec<E>,
    pub heads: Vec<ReadHead>,
    pub input: Vec<E>,
    pub eta: E,
}

fn shift(f: &mut Linear, g: E, first: usize, labels: &[E], t: Vec<E>) {
    let mut col = vec![E::zero(); 3 * K];
    for (j, &v) in labels.iter().enumerate() {
        col[first + j] = g * v
    }
    f.goal -= sum(&t) * sum(&col) * (mark() - num(1 << 31));
    for (b, w) in col.as_chunks::<K>().0.iter().enumerate() {
        f.word(ATT + b, t.clone(), w.to_vec());
        f.word(ATT + 3 + b, t.clone(), scaled(w, num(BASE)));
    }
}
fn masses(f: &mut Linear, q: &[E], eta: E) {
    let mut current = vec![E::zero(); 3 * K];
    let mut prev = current.clone();
    for j in 0..A {
        current[j] = -eta * q[T + 2 * j];
        prev[j] = eta * q[T + 2 * j + 1];
    }
    let t = &q[..T];
    f.goal += sum(t) * (scale(sum(&current), MASS) - scale(sum(&prev), MASS + 1));
    for b in 0..3 {
        f.word(ATT + 6 + b, t.to_vec(), current[b * K..][..K].to_vec());
        f.word(ATT + 9 + b, t.to_vec(), prev[b * K..][..K].to_vec());
    }
}
impl Lookup {
    pub fn read(
        io: &mut Wire,
        f: &mut Linear,
        r: &Registration,
        a: &Advice,
        p: &Prefix,
    ) -> Result<Self> {
        let q = io.draw(T + 2 * A);
        let other = io.take(3)?;
        let z = io.coin();
        let root = io.bytes(256)?.to_vec();
        let total = io.field()?;
        let poles = Poles::draw(io);
        let column = Column::begin(io, r, z, total)?;
        let mut kernel = E::zero();
        let mut ends = vec![];
        for k in [28, 28, 28, 27, 25] {
            let (part, end) = fraction_tree(io, poles, k)?;
            kernel += part;
            ends.push(end);
        }
        let mut gates = vec![];
        let mut triangle = Vec::with_capacity(4);
        let mut heads = Vec::with_capacity(A);
        let mut diag = vec![];
        let mut diag_entries = vec![];
        for (i, end) in ends.into_iter().enumerate() {
            let g = io.coin();
            let w = io.coin();
            f.goal += g * end.key + w * end.weight;
            let x = &end.x;
            if i == 4 {
                column.sites(f, x, g, w)?
            }
            let w = if column.active { w } else { E::zero() };
            let h = eq(&x[19..]);
            let (first, count, skip) = [
                (0, 0, 0),
                (0, 340, 172),
                (340, 512, 0),
                (852, 256, 0),
                (1108, 44, 0),
            ][i];
            if i < 2 {
                let col = eq(&x[..9]);
                let time = eq(&x[9..19]);
                for &s in &h[..if i == 0 { 512 } else { 172 }] {
                    let l = gates.len() / 19;
                    f.goal -= w * s;
                    let up = time
                        .iter()
                        .enumerate()
                        .map(|(t, &v)| v * p.time[t] * p.suffix[2 * l + 2])
                        .collect();
                    gates.push(Gate {
                        time: [time.clone(), up],
                        beta: [scaled(&col, g * s), scaled(&col, w * s * z)],
                    });
                }
            }
            if count != 0 {
                let k = eq(&x[..10]);
                let u = eq(&x[10..19]);
                let mut left = E::zero();
                let mut right = E::zero();
                let mut time = vec![E::zero(); T];
                for j in 0..T {
                    left += k[j];
                    time[j] = if j < T / 2 {
                        u[T / 2 - 1 - j] * right
                    } else {
                        u[j - T / 2] * left
                    };
                    right += k[T - 1 - j];
                }
                let labels = &h[skip..skip + count];
                shift(f, g, first, labels, time);
                let slab = triangle.len();
                triangle.push(Causal {
                    key: k,
                    query: (0..T)
                        .map(|t| u[if t < T / 2 { T / 2 - 1 - t } else { t - T / 2 }])
                        .collect(),
                    diagonal: vec![E::zero(); T],
                });
                assert_eq!(heads.len(), first);
                for &s in labels {
                    heads.push((slab, -g * s, w * s));
                }
            }
            if i == 4 {
                let mut t = eq(&x[..9]);
                t.resize(T, E::zero());
                let a = eq(&x[9..]);
                let labels = &a[44 * T..][..A];
                diag_entries = labels.iter().map(|&v| (-g * v, w * v)).collect::<Vec<_>>();
                shift(f, g, 0, labels, t.clone());
                diag = t;
            }
        }
        column.finish(f, z, kernel, io.coin());
        let coeff = io.coin();
        let eta = coeff * z * z;
        f.goal += coeff * (total - other[0] - z * other[1] - z * z * z * other[2]) - eta * p.state;
        masses(f, &q, eta);
        let mut input = vec![E::zero(); EMB * K];
        for (t, &id) in a.ids.iter().enumerate() {
            input[id] -= scale(eta * p.suffix[0] * p.time[t], 1 << 28)
        }
        // F5497–F5498. Row sums need two tests per profile. The
        // value difference loses the entire separate diagonal.
        let projections = |v: &[E]| (sum(v), z * dot(v, &q[..T]));
        let (ds, dt) = projections(&diag);
        let mut paths = vec![];
        for tri in &triangle {
            let rows = tri.row_sums();
            let (s, t) = projections(&rows);
            let mut col = tri.suffix(&p.time);
            for j in 0..T {
                col[j] -= p.time[j] * rows[j];
            }
            paths.push((s, t, f.profile(col)));
        }
        let baseline = f.profile(p.time.clone());
        assert_eq!((heads.len(), diag_entries.len()), (A, A));
        let heads = heads
            .into_iter()
            .zip(diag_entries)
            .enumerate()
            .map(|(h, ((slab, key, a), (diag, b)))| {
                let v = q[T + 2 * h] + z * q[T + 2 * h + 1];
                let (s, t, path) = paths[slab];
                f.goal -= a * (s + v * t) + b * (ds + v * dt);
                let u = scale(p.suffix[2 * (h / 32) + 1], 64);
                ReadHead {
                    slab,
                    key,
                    diag,
                    value: [(path, z * a * u), (baseline, scale(-eta * u, MASS))],
                }
            })
            .collect();
        Ok(Self {
            root,
            query: column.query,
            gates,
            triangle,
            diag,
            heads,
            input,
            eta,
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
