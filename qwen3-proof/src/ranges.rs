//! One unsigned alphabet for the virtual and explicit short words.
use crate::{
    arithmetic::B,
    check,
    forward::{Engine, Trace},
    gkr::{self, End},
    linear::{masked, scaled, sum, Linear},
    matrix::{Read, Term},
    model::*,
    pcs::{Registration, E},
    trace::*,
    vocab::Top,
    wire::{eq, num, scale, Wire},
    Result,
};
use jolt_field::{One, Zero};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
enum Word {
    State(usize),
    Upper(usize),
    Qkv(usize),
    Rotation(usize, bool),
    High(usize),
    Out(usize),
}
fn layout(p: &Advice, device: bool) -> Vec<Word> {
    let mut v = vec![];
    for s in 0..STAGES {
        v.extend([
            Word::State(H + s),
            Word::State(U + s),
            Word::Upper(s),
            Word::State(LO + s),
        ]);
    }
    for b in 0..4 * L {
        v.extend([Word::State(Y + b), Word::Qkv(b)])
    }
    for b in 0..3 * L {
        v.extend([
            Word::State(ROT + b),
            Word::State(HIGH + b),
            Word::High(b),
            Word::Rotation(b, false),
        ]);
        let n = p.shape.live * 8;
        if device || p.roots[b * n..][..n].iter().any(|u| u.d < B) {
            v.push(Word::Rotation(b, true))
        }
    }
    v.extend((0..EMB).map(Word::Out));
    v
}
pub struct Range {
    words: Vec<Word>,
    data: Vec<Vec<u16>>,
    counts: Vec<u32>,
}
fn materialize(
    w: Word,
    p: &Advice,
    e: &dyn Engine,
    tr: &Trace,
    planes: &[Tile],
) -> Result<Vec<u16>> {
    let n = p.shape.live;
    let mut out = vec![0; p.shape.size()];
    match w {
        Word::State(id) => {
            for (dst, &v) in out[..n * K].iter_mut().zip(planes[id].iter()) {
                *dst = (i64::from(v) + B / 2) as u16
            }
        }
        Word::Upper(s) => {
            for (i, v) in out[..n * K].iter_mut().enumerate() {
                *v = (i64::from(planes[U + s][i]) + B / 2 + B - p.dir(s, i / K).upper())
                    .try_into()?;
            }
        }
        Word::Qkv(b) => {
            let l = b / 4;
            let x: Vec<_> = tr.stages[2 * l].h.iter().map(|&v| i64::from(v)).collect();
            let raw = e.project(EMB + 21 * l + b % 4, &x, false);
            for (i, &v) in raw.iter().enumerate() {
                out[i] = (B / 2 + v - B * i64::from(tr.blocks[l].y[b % 4][i])).try_into()?
            }
        }
        Word::High(b) => {
            for (i, v) in out[..n * K].iter_mut().enumerate() {
                *v = (i64::from(planes[HIGH + b][i]) + B / 2 + B
                    - p.root(b, i / K, i / 128 % 8).upper)
                    .try_into()?;
            }
        }
        Word::Rotation(b, extra) => {
            for (j, y) in tr.blocks[b / 3].y[b % 3]
                .as_chunks::<128>()
                .0
                .iter()
                .enumerate()
            {
                let root = p.root(b, j / 8, j % 8);
                for i in 0..128 {
                    let idx = j * 128 + i;
                    let z = numerator(&e.model().c, b / 3, j / 8, b % 3 == 2, y, i);
                    let v = z + root.d / 2
                        - root.d * i64::from(planes[ROT + b][idx])
                        - root.stride * (i64::from(planes[HIGH + b][idx]) + B / 2);
                    out[idx] = (v + if extra { B - root.width() } else { 0 }).try_into()?;
                }
            }
        }
        Word::Out(..) => unreachable!(),
    }
    Ok(out)
}

fn head_coeff(p: &Advice, b: usize, a: &[E], f: impl Fn(Root) -> i64) -> Vec<E> {
    let mut out = vec![E::zero(); p.shape.n * 8];
    for t in 0..p.shape.live {
        for h in 0..8 {
            out[t * 8 + h] = scale(a[t], f(p.root(b, t, h)))
        }
    }
    out
}
fn head_constant(coeff: &[E], col: &[E]) -> E {
    let mut sums = [E::zero(); 8];
    for v in coeff.as_chunks::<8>().0 {
        for (s, &x) in sums.iter_mut().zip(v) {
            *s += x
        }
    }
    col.as_chunks::<128>()
        .0
        .iter()
        .zip(sums)
        .fold(E::zero(), |s, (v, b)| s + b * sum(v))
}

struct Terminal<'a> {
    r: &'a Registration,
    p: &'a Advice,
    top: &'a Top,
    f: &'a mut Linear,
    terms: &'a mut Vec<Term>,
}
impl Terminal<'_> {
    fn push(&mut self, w: Word, a: Vec<E>, b: &[E]) {
        let f = &mut self.f;
        let p = self.p;
        match w {
            Word::State(id) => {
                f.goal -= scale(sum(&a) * sum(b), B / 2 - center(id));
                for &(i, d) in &p.extra[id] {
                    f.goal += scale(a[i / K] * b[i % K], d);
                }
                f.rank(id, a, b.to_vec());
            }
            Word::Upper(s) => {
                let id = U + s;
                for &(i, d) in &p.extra[id] {
                    f.goal += scale(a[i / K] * b[i % K], d);
                }
                let bias = (0..p.shape.live)
                    .fold(E::zero(), |z, t| z + scale(a[t], B - p.dir(s, t).upper()));
                f.goal -= bias * sum(b);
                f.rank(id, a, b.to_vec())
            }
            Word::Qkv(k) => {
                let l = k / 4;
                f.goal -= scale(sum(&a) * sum(b), B / 2);
                f.rank(Y + k, scaled(&a, num(-B)), b.to_vec());
                self.terms.push(Term {
                    lhs: Read::direction(EMB + 21 * l + k % 4, 2 * l, a),
                    rhs: None,
                    beta: b.to_vec(),
                });
            }
            Word::High(k) => {
                let bias = head_coeff(p, k, &a, |root| B - root.upper);
                f.goal -= head_constant(&bias, b);
                f.rank(HIGH + k, a, b.to_vec());
            }
            Word::Rotation(k, extra) => {
                let bias = head_coeff(p, k, &a, |root| {
                    root.d / 2 + if extra { B - root.width() } else { 0 }
                });
                f.goal -= head_constant(&bias, b);
                f.rank(
                    HIGH + k,
                    head_coeff(p, k, &a, |root| -root.stride),
                    b.to_vec(),
                );
                f.rank(ROT + k, head_coeff(p, k, &a, |root| -root.d), b.to_vec());
                f.rope(Y + k / 3 * 4 + k % 3, a, b.to_vec())
            }
            Word::Out(tile) => self.top.direct(self.r, tile, &a, b, f, self.terms),
        }
    }
}

const CHUNK: usize = 1 << 25;
impl Range {
    pub fn exchange(
        io: &mut Wire,
        p: &Advice,
        source: Option<(&dyn Engine, &Trace, &[Tile])>,
        output: Vec<Vec<u16>>,
    ) -> Result<Self> {
        let words = layout(p, io.device);
        let mut data = Vec::new();
        let mut counts = vec![0u32; 65536];
        let group = (if io.device { 1 << 27 } else { CHUNK }) / p.shape.size();
        let mut total = 0;
        for chunk in words.chunks(group) {
            total += chunk.len().next_power_of_two() * p.shape.size()
        }
        if let Some((e, t, z)) = source {
            for &w in &words[..words.len() - EMB] {
                data.push(materialize(w, p, e, t, z)?)
            }
            data.extend(output);
            check(data.len() == words.len(), "range table count")?;
            counts = data
                .par_iter()
                .fold(
                    || vec![0u32; 65536],
                    |mut a, v| {
                        for &x in v {
                            a[x as usize] += 1
                        }
                        a
                    },
                )
                .reduce_with(|mut x, y| {
                    for (a, b) in x.iter_mut().zip(y) {
                        *a += b
                    }
                    x
                })
                .unwrap();
            counts[0] += (total - words.len() * p.shape.size()) as u32;
        }
        let bytes: Vec<u8> = counts.iter().flat_map(|a| a.to_le_bytes()).collect();
        for (&b, v) in io
            .fixed(65536 * 4, &bytes)?
            .as_chunks::<4>()
            .0
            .iter()
            .zip(&mut counts)
        {
            *v = u32::from_le_bytes(b)
        }
        check(
            counts.iter().map(|&x| u64::from(x)).sum::<u64>() == total as u64,
            "range histogram",
        )?;
        Ok(Self {
            words,
            data,
            counts,
        })
    }
    pub fn reduce(
        self,
        io: &mut Wire,
        r: &Registration,
        p: &Advice,
        top: &Top,
        f: &mut Linear,
        terms: &mut Vec<Term>,
    ) -> Result<()> {
        let poles = [io.coin(), io.coin()];
        let mut expected = [E::one(); 2];
        let mut product = expected;
        for j in 0..2 {
            expected[j] = self
                .counts
                .par_iter()
                .enumerate()
                .map(|(v, &n)| gkr::pow(poles[j] - num(v as i64), n))
                .reduce(E::one, |a, b| a * b);
            check(!expected[j].is_zero(), "range pole")?;
        }
        let group = (if io.device { 1 << 27 } else { CHUNK }) / p.shape.size();
        let mut ends = vec![];
        let mut data = self.data.into_iter();
        for chunk in self.words.chunks(group) {
            let size = chunk.len().next_power_of_two() * p.shape.size();
            let mut v = Vec::new();
            if io.author {
                v.reserve(size);
                for row in data.by_ref().take(chunk.len()) {
                    v.extend(row)
                }
                v.resize(size, 0);
            }
            let (roots, end) = gkr::range_tree(io, poles, size.ilog2() as usize, &v)?;
            for j in 0..2 {
                product[j] *= roots[j]
            }
            ends.push(end)
        }
        check(product == expected, "range product")?;
        let mut terminal = Terminal {
            r,
            p,
            top,
            f,
            terms,
        };
        for (chunk, End { x, v }) in self.words.chunks(group).zip(ends) {
            let tag = io.coin();
            terminal.f.goal += tag * v;
            let b = eq(&x[..10]);
            let a = masked(&x[10..p.shape.vars()], p.shape.live);
            for (&w, u) in chunk.iter().zip(eq(&x[p.shape.vars()..])) {
                terminal.push(w, scaled(&a, u * tag), &b);
            }
        }
        Ok(())
    }
}
pub fn layout_size(p: &Advice) -> usize {
    layout(p, false).len()
}
