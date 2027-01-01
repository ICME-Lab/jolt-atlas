//! Shared polynomial column for FFN activations and causal attention.
//! The coefficient at z² is the projected update plus both mass totals.
//! No other coefficient can be chosen after z.
use crate::{
    arithmetic::{mass, MASS},
    check,
    dictionary::{mark, Alphabet, Table},
    forward::{Engine, Trace},
    gkr::{add, MixedEnd, Poles},
    linear::{masked, scaled, sum, Causal, Linear},
    matrix::{self, Read, Term},
    model::*,
    pcs::{Query, E},
    policy::Request,
    trace::*,
    wire::{eq, num, scale, Wire},
    Result,
};
use jolt_field::{One, Zero};
use rayon::prelude::*;

const FF: usize = 3 * L;
const HEADS: usize = 16 * L;
const BLOCK: usize = 1 << 24;
struct Test {
    p: Vec<E>,
    c: Vec<E>,
    stage: Vec<E>,
    masses: Vec<E>,
    lo: Vec<E>,
}
impl Test {
    fn new(io: &mut Wire, p: &Advice, prefix: Option<&crate::linear::Prefix>) -> Self {
        Self {
            p: prefix.map_or_else(
                || {
                    if io.vectors {
                        let mut t = io.draw(p.shape.n);
                        t[p.shape.live..].fill(E::zero());
                        t
                    } else {
                        masked(&io.draw(p.shape.n.ilog2() as usize), p.shape.live)
                    }
                },
                |q| q.p.clone(),
            ),
            c: prefix.map_or_else(
                || {
                    if io.vectors {
                        io.draw(K)
                    } else {
                        eq(&io.draw(10))
                    }
                },
                |q| q.c.clone(),
            ),
            lo: prefix.map(|q| q.lo.clone()).unwrap_or_default(),
            stage: io.draw(STAGES),
            masses: io.draw(HEADS * p.shape.live * 2),
        }
    }
    fn tags(&self, h: usize, t: usize) -> [E; 2] {
        let i = 2 * (t * HEADS + h);
        [self.masses[i], self.masses[i + 1]]
    }
    fn ff(&self, l: usize, t: usize) -> E {
        self.p[t] * self.stage[l * 2 + 2]
    }
    fn att(&self, l: usize, t: usize) -> E {
        self.p[t] * self.stage[l * 2 + 1]
    }
}

struct Gate {
    u0: Vec<i32>,
    u1: Vec<i32>,
    d0: Vec<E>,
    d1: Vec<E>,
}
struct Attention {
    gaps: Vec<i32>,
    v: Vec<E>,
}
struct Data<'a> {
    tr: &'a Trace,
    gates: Vec<Gate>,
    att: Vec<Attention>,
}
fn tri(t: usize) -> usize {
    t * (t + 1) / 2
}
impl<'a> Data<'a> {
    fn generate(e: &dyn Engine, tr: &'a Trace, p: &Advice, test: &Test) -> Result<Self> {
        let t = p.shape.live;
        let mut gates = Vec::with_capacity(FF);
        let model = e.model();
        for l in 0..L {
            let h: Vec<_> = tr.stages[l * 2 + 1]
                .h
                .iter()
                .map(|&v| i64::from(v))
                .collect();
            for i in 0..3 {
                let tile = EMB + 21 * l + i;
                let up = |j| {
                    e.project(tile + j, &h, false)
                        .into_iter()
                        .map(|a| i32::try_from(a).expect("Up bound"))
                        .collect()
                };
                gates.push(Gate {
                    u0: up(9),
                    u1: up(12),
                    d0: vec![],
                    d1: vec![],
                })
            }
        }
        gates.par_iter_mut().enumerate().for_each(|(b, a)| {
            let tile = EMB + 21 * (b / 3) + b % 3;
            a.d0 = matrix::projection(model, tile + 15, &test.c, false);
            a.d1 = matrix::projection(model, tile + 18, &test.c, false);
        });
        let o: Vec<_> = (0..2 * L)
            .into_par_iter()
            .map(|b| matrix::projection(model, EMB + 21 * (b / 2) + 4 + b % 2, &test.c, false))
            .collect();
        let att = (0..HEADS)
            .into_par_iter()
            .map(|h| -> Result<Attention> {
                let block = &tr.blocks[h / 16];
                let kv = h % 16 / 2 * 128;
                let coeff = &o[h / 8][h % 8 * 128..][..128];
                let mut gaps = Vec::with_capacity(tri(t));
                let mut v = Vec::with_capacity(t);
                for i in 0..t {
                    let q = &block.rot[h % 16 / 8][i * K + h % 8 * 128..][..128];
                    let shift = p.row(h / 16, i, h % 16).shift;
                    for j in 0..=i {
                        let k = &block.rot[2][j * K + kv..][..128];
                        let score = q
                            .iter()
                            .zip(k)
                            .map(|(&x, &y)| i64::from(x) * i64::from(y))
                            .sum::<i64>();
                        check(
                            (0..131072).contains(&(shift - score)),
                            "unsupported shifted score",
                        )?;
                        gaps.push((shift - score) as i32)
                    }
                    v.push(
                        coeff
                            .iter()
                            .zip(&block.y[3][i * K + kv..])
                            .fold(E::zero(), |s, (&x, &y)| s + scale(x, i64::from(y))),
                    )
                }
                Ok(Attention { gaps, v })
            })
            .collect::<Result<_>>()?;
        Ok(Self { tr, gates, att })
    }
    fn other(&self, c: &Constants, a: &Test) -> [E; 4] {
        let ff = self
            .gates
            .par_iter()
            .enumerate()
            .map(|(b, g)| {
                let keys = &self.tr.blocks[b / 3].gate[b % 3];
                let mut out = [E::zero(); 4];
                for (t, row) in keys.as_chunks::<K>().0.iter().enumerate() {
                    let u = a.ff(b / 3, t);
                    let mut tmp = [E::zero(); 3];
                    let mut f0 = 0i64;
                    let mut f1 = 0i64;
                    for (i, &x) in row.iter().enumerate() {
                        let (v, w) = c.label(x);
                        let v = i64::from(v);
                        let w = i64::from(w);
                        let r = i64::from(g.u0[t * K + i]);
                        let s = i64::from(g.u1[t * K + i]);
                        f0 += v;
                        f1 += w;
                        tmp[0] += scale(g.d0[i], r * v);
                        tmp[1] += scale(g.d0[i], s * w) + scale(g.d1[i], r * w + s * v);
                        tmp[2] += scale(g.d1[i], s * w)
                    }
                    out[0] += num(f0);
                    out[1] += num(f1) + u * tmp[0];
                    out[2] += u * tmp[1];
                    out[3] += u * tmp[2]
                }
                out
            })
            .reduce(|| [E::zero(); 4], add);
        let att = self
            .att
            .par_iter()
            .enumerate()
            .map(|(h, a0)| {
                let mut out = [E::zero(); 4];
                for t in 0..a0.v.len() {
                    let mut e = 0;
                    let mut prev = 0;
                    let mut w = E::zero();
                    for k in 0..=t {
                        let gap = i64::from(a0.gaps[tri(t) + k]);
                        let s = mass(c, gap - 1);
                        prev += s;
                        e += mass(c, gap);
                        if s != 0 {
                            w += scale(a0.v[k], s)
                        }
                    }
                    let [u, v] = a.tags(h, t);
                    out[0] += num(prev);
                    out[1] += num(e) + scale(u, prev) + a.att(h / 16, t) * w;
                    out[2] += scale(v, e);
                }
                out
            })
            .reduce(|| [E::zero(); 4], add);
        add(ff, att)
    }
    fn gate(&self, a: &Test, z: E, b: usize, t: usize, j: usize) -> (i32, E) {
        let g = &self.gates[b];
        let i = t * K + j;
        let key = self.tr.blocks[b / 3].gate[b % 3][i];
        let up = num(i64::from(g.u0[i])) + scale(z, i64::from(g.u1[i]));
        (
            key,
            E::one() + z * a.ff(b / 3, t) * up * (g.d0[j] + z * g.d1[j]),
        )
    }
    fn gap(&self, a: &Test, z: E, h: usize, t: usize, k: usize) -> (usize, E) {
        let g = &self.att[h];
        let [u, v] = a.tags(h, t);
        (
            g.gaps[tri(t) + k] as usize,
            E::one() + z * (a.att(h / 16, t) * g.v[k] + u + z * v),
        )
    }
    fn histogram(&self, d: &Alphabet, a: &Test, z: E, n: usize) -> Vec<E> {
        let mut hist = vec![E::zero(); d.size()];
        for b in 0..FF {
            for t in 0..n {
                for j in 0..K {
                    let (g, w) = self.gate(a, z, b, t, j);
                    hist[d.index(g)] += w;
                }
            }
        }
        for h in 0..HEADS {
            for t in 0..n {
                for k in 0..=t {
                    let (g, w) = self.gap(a, z, h, t, k);
                    hist[g] += w;
                }
            }
        }
        hist
    }
}
#[derive(Copy, Clone, Debug, PartialEq)]
enum Kind {
    Gate,
    Triangle,
    Diagonal,
}
#[derive(Clone, Copy)]
struct Piece {
    kind: Kind,
    start: usize,
    used: usize,
    length: usize,
}
fn layout(n: usize, device: bool) -> Vec<Piece> {
    let mut v = vec![];
    for (kind, count, size) in [
        (Kind::Gate, FF, n * K),
        (Kind::Triangle, HEADS, n / 2 * n),
        (Kind::Diagonal, HEADS, n / 2),
    ] {
        let step = (if device { 1 << 26 } else { BLOCK }) / size;
        for start in (0..count).step_by(step) {
            let used = (count - start).min(step);
            v.push(Piece {
                kind,
                start,
                used,
                length: used.next_power_of_two() * size,
            })
        }
    }
    v
}
fn reflected(n: usize, i: usize) -> (usize, usize) {
    let t = i / n + n / 2;
    let k = i % n;
    if k <= t {
        (t, k)
    } else {
        (n - 1 - t, n - 1 - k)
    }
}
impl Piece {
    fn sites(self, data: &Data, a: &Test, z: E, s: Shape) -> Vec<[E; 2]> {
        let n = s.n;
        (0..self.length)
            .into_par_iter()
            .map(|i| {
                let vacant = [E::zero(); 2];
                if self.kind == Kind::Gate {
                    let j = i / s.size();
                    let t = i / K % n;
                    if j >= self.used || t >= s.live {
                        return vacant;
                    }
                    let (g, w) = data.gate(a, z, self.start + j, t, i % K);
                    return [num(i64::from(g)), w];
                }
                let (j, t, k) = if self.kind == Kind::Diagonal {
                    let t = i % (n / 2);
                    (i / (n / 2), t, t)
                } else {
                    let size = n / 2 * n;
                    let (t, k) = reflected(n, i % size);
                    (i / size, t, k)
                };
                if j >= self.used || t >= s.live {
                    return vacant;
                }
                let (g, w) = data.gap(a, z, self.start + j, t, k);
                [mark() + num(g as i64), w]
            })
            .collect()
    }
}

pub struct Lookup {
    pub table: Table,
    pub query: Query,
    pub scores: Vec<Causal>,
}
struct Sink<'a> {
    a: &'a Test,
    z: E,
    p: &'a Advice,
    f: &'a mut Linear,
    terms: &'a mut Vec<Term>,
    key: Vec<Causal>,
    value: Vec<Causal>,
}
impl Sink<'_> {
    fn terminal(&mut self, io: &mut Wire, piece: Piece, end: MixedEnd) {
        let n = self.p.shape.n;
        let t = self.p.shape.live;
        let bits = n.ilog2() as usize;
        let g = io.coin();
        let w = io.coin();
        self.f.goal += g * end.key + w * end.weight;
        let x = &end.x;
        match piece.kind {
            Kind::Gate => {
                let b = eq(&x[..10]);
                let time = masked(&x[10..10 + bits], t);
                for (i, s) in eq(&x[10 + bits..]).into_iter().take(piece.used).enumerate() {
                    let id = piece.start + i;
                    let l = id / 3;
                    self.f.goal -= w * s * sum(&time);
                    let tile = EMB + 21 * l + id % 3;
                    self.terms.push(Term {
                        beta: scaled(&b, g * s),
                        lhs: Read::direction(tile + 6, l * 2 + 1, time.clone()),
                        rhs: None,
                    });
                    let u = time
                        .iter()
                        .enumerate()
                        .map(|(j, &q)| q * self.a.ff(l, j))
                        .collect();
                    self.terms.push(matrix::mix_tile(
                        tile + 9,
                        self.z,
                        self.a.c.clone(),
                        u,
                        2 * l + 1,
                        scaled(&b, w * s * self.z),
                    ))
                }
            }
            Kind::Triangle => {
                let k = eq(&x[..bits]);
                let q = eq(&x[bits..2 * bits - 1]);
                for (i, s) in eq(&x[2 * bits - 1..])
                    .into_iter()
                    .take(piece.used)
                    .enumerate()
                {
                    let h = piece.start + i;
                    let a = &mut self.key[h];
                    let b = &mut self.value[h];
                    a.key.copy_from_slice(&k);
                    b.key.copy_from_slice(&k);
                    for j in 0..t {
                        let beta = if j < n / 2 {
                            q[n / 2 - 1 - j]
                        } else {
                            q[j - n / 2]
                        };
                        a.query[j] = g * s * beta;
                        b.query[j] = w * s * beta;
                    }
                }
            }
            Kind::Diagonal => {
                let d = eq(&x[..bits - 1]);
                for (i, s) in eq(&x[bits - 1..]).into_iter().take(piece.used).enumerate() {
                    let h = piece.start + i;
                    for (j, &u) in d.iter().take(t).enumerate() {
                        self.key[h].diagonal[j] = g * s * u;
                        self.value[h].diagonal[j] = w * s * u;
                    }
                }
            }
        }
    }
    fn discharge(mut self, req: &Request, eta: E, total: E, device: bool) -> Vec<Causal> {
        let n = self.p.shape.n;
        let t = self.p.shape.live;
        let a = self.a;
        let z = self.z;
        self.f.goal += eta * total;
        let eta = eta * z * z;
        for s in 0..STAGES {
            let delta = a.stage[s] - a.stage.get(s + 1).copied().unwrap_or_default();
            self.f.state(
                self.p,
                s,
                &scaled(&a.p, eta * delta),
                &a.c,
                a.lo.get(s).map(|x| *x * eta * delta),
            );
        }
        let mut input = vec![E::zero(); EMB * K];
        for (i, id) in req.ids().enumerate() {
            input[id as usize] -= scale(eta * a.stage[0] * a.p[i], 1 << 24)
        }
        for (tile, b) in input.as_chunks::<K>().0.iter().enumerate() {
            if device || b.iter().any(|x| !x.is_zero()) {
                self.terms
                    .push(matrix::plain(tile, a.c.clone(), b.to_vec()))
            }
        }
        for b in 0..2 * L {
            let mut v = vec![E::zero(); 8 * n];
            for i in 0..8 {
                let h = b * 8 + i;
                let l = h / 16;
                let key = self.key[h].row_sums();
                let weight = self.value[h].row_sums();
                let u: Vec<_> = (0..n).map(|j| a.att(l, j)).collect();
                let tail = self.value[h].suffix(&u);
                for j in 0..t {
                    let row = self.p.row(l, j, h % 16);
                    let [m, f] = a.tags(h, j);
                    self.f.goal -= eta * (scale(m, row.total) + scale(f, row.predecessor));
                    self.f.goal -= key[j] * (mark() + num(row.shift))
                        + weight[j] * (E::one() + z * (m + z * f));
                    v[j * 8 + i] = z * tail[j] - scale(eta * u[j], MASS - row.total);
                    self.key[h].query[j] = -self.key[h].query[j];
                    self.key[h].diagonal[j] = -self.key[h].diagonal[j];
                }
            }
            self.terms.push(matrix::value_term(b, v, a.c.clone()))
        }
        self.key
    }
}

pub struct Instance<'a> {
    pub prefix: Option<crate::linear::Prefix>,
    pub c: &'a Constants,
    pub request: &'a Request,
    pub advice: &'a Advice,
    pub source: Option<(&'a dyn Engine, &'a Trace)>,
}
pub fn run(
    io: &mut Wire,
    instance: &Instance<'_>,
    d: &Alphabet,
    f: &mut Linear,
    terms: &mut Vec<Term>,
) -> Result<Lookup> {
    let c = instance.c;
    let p = instance.advice;
    let a = Test::new(io, p, instance.prefix.as_ref());
    let mut other = [E::zero(); 4];
    let mut data = None;
    if let Some((e, tr)) = instance.source {
        let info = Data::generate(e, tr, p, &a)?;
        other = info.other(c, &a);
        data = Some(info);
    }
    io.fields(&mut other)?;
    let z = io.coin();
    let hist = data
        .as_ref()
        .map(|data| data.histogram(d, &a, z, p.shape.live))
        .unwrap_or_default();
    let table = Table::bind(io, d, c, z, hist)?;
    let poles = Poles::draw(io);
    let mut kernel = E::zero();
    let mut ends = vec![];
    for piece in layout(p.shape.n, io.device) {
        let sites = data
            .as_ref()
            .map(|v| piece.sites(v, &a, z, p.shape))
            .unwrap_or_default();
        let (partial, end) =
            crate::gkr::fraction_tree(io, poles, piece.length.ilog2() as usize, &sites)?;
        kernel += partial;
        ends.push((piece, end));
    }
    drop(data);
    let query = table.finish(io, d, c, z, poles, kernel)?;
    let new_scores = || (0..HEADS).map(|_| Causal::empty(p.shape.n)).collect();
    let mut sink = Sink {
        a: &a,
        z,
        p,
        f,
        terms,
        key: new_scores(),
        value: new_scores(),
    };
    for (piece, end) in ends {
        sink.terminal(io, piece, end)
    }
    let total = table.total - other[0] - z * other[1] - z * z * z * (other[2] + z * other[3]);
    let scores = sink.discharge(instance.request, io.coin(), total, io.device);
    Ok(Lookup {
        table,
        query,
        scores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn triangle_exactly_once() {
        for n in [2, 4, 8, 16, 128, 1024] {
            let mut v = vec![false; tri(n)];
            for t in 0..n / 2 {
                v[tri(t) + t] = true
            }
            for i in 0..n * n / 2 {
                let (t, k) = reflected(n, i);
                assert!(k <= t && !v[tri(t) + k]);
                v[tri(t) + k] = true;
            }
            assert!(v.iter().all(|&x| x))
        }
    }
}
