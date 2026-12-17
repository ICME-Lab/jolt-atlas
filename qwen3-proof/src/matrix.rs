//! Row-first matrix proof. All linear maps, including the tied vocabulary,
//! reach the same (column,row) point in the registered tiles.
use crate::{
    batch, check,
    forward::Trace,
    linear::{scaled, Linear},
    model::*,
    pcs::{Query, E, F, P},
    trace::Y,
    wire::{dot, eq, scale, Wire},
    Result,
};
use jolt_field::{One, Ring, Zero};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub enum Input {
    Known(Vec<E>),
    Direction(usize, Vec<E>),
    // Per-token weights for the eight heads of this O tile.
    Values(usize, Vec<E>),
}
#[derive(Clone, Debug)]
pub struct Read {
    pub tile: usize,
    pub mix: Option<E>,
    pub input: Input,
}
impl Read {
    pub fn known(tile: usize, x: Vec<E>) -> Self {
        Self {
            tile,
            mix: None,
            input: Input::Known(x),
        }
    }
    pub fn direction(tile: usize, s: usize, time: Vec<E>) -> Self {
        Self {
            tile,
            mix: None,
            input: Input::Direction(s, time),
        }
    }
    pub fn mixed(mut self, z: E) -> Self {
        self.mix = Some(z);
        self
    }
}
pub struct Term {
    pub beta: Vec<E>,
    pub lhs: Read,
    pub rhs: Option<Read>,
}

pub fn plain(tile: usize, src: Vec<E>, beta: Vec<E>) -> Term {
    Term {
        beta,
        lhs: Read::known(tile, src),
        rhs: None,
    }
}
pub fn mix_tile(
    tile: usize,
    z: E,
    col: Vec<E>,
    time: Vec<E>,
    direction: usize,
    beta: Vec<E>,
) -> Term {
    Term {
        beta,
        lhs: Read::direction(tile, direction, time).mixed(z),
        rhs: Some(Read::known(tile + 6, col).mixed(z)),
    }
}
pub fn value_term(b: usize, time: Vec<E>, col: Vec<E>) -> Term {
    let tile = EMB + 21 * (b / 2) + 4 + b % 2;
    Term {
        beta: vec![E::one(); K],
        lhs: Read {
            tile,
            mix: None,
            input: Input::Values(b, time),
        },
        rhs: Some(Read::known(tile, col)),
    }
}

fn signed(x: i128) -> F {
    F::from_u64(x.rem_euclid(i128::from(P)) as u64)
}
pub(crate) fn lift(x: [i128; 2]) -> E {
    E::new(signed(x[0]), signed(x[1]))
}
pub(crate) fn words(x: E) -> [i128; 2] {
    x.coeffs.map(|a| i128::from(a.to_canonical_u64()))
}
pub(crate) fn accumulate(a: &mut [i128; 2], x: [i128; 2], w: i64) {
    a[0] += x[0] * i128::from(w);
    a[1] += x[1] * i128::from(w);
}
/// At most 2^18 exact edges times a 64-bit coordinate times a signed
/// 16-bit weight is below 2^97. Reduce once per output coordinate.
pub fn embedding_sum(model: &Model, ids: &[(usize, E)]) -> Vec<E> {
    let mut v = vec![[0; 2]; K];
    for &(id, tag) in ids {
        let z = words(tag);
        for (a, &w) in v.iter_mut().zip(model.embed(id as u32)) {
            accumulate(a, z, i64::from(w))
        }
    }
    v.into_iter().map(lift).collect()
}
/// The inputs are signed integer witnesses, with at most 1024 terms per sum.
pub fn transpose_sum(a: &[i32], r: &[E]) -> Vec<E> {
    let mut v = vec![[0; 2]; K];
    for (row, &z) in a.as_chunks::<K>().0.iter().zip(r) {
        let p = words(z);
        for (x, &t) in v.iter_mut().zip(row) {
            accumulate(x, p, i64::from(t))
        }
    }
    v.into_iter().map(lift).collect()
}

pub fn projection(model: &Model, tile: usize, x: &[E], transpose: bool) -> Vec<E> {
    assert_eq!(x.len(), K);
    let mut src = x.to_vec();
    if !transpose {
        if let Some(shifts) = model.c.shift(tile) {
            for (v, s) in src.iter_mut().zip(shifts) {
                *v = scale(*v, 1 << s)
            }
        }
    }
    let coeff = src.iter().copied().map(words).collect::<Vec<_>>();
    let mut v = vec![[0; 2]; K];
    for (i, row) in model.tile(tile).as_chunks::<K>().0.iter().enumerate() {
        if transpose {
            for (j, &w) in row.iter().enumerate() {
                accumulate(&mut v[j], coeff[i], i64::from(w))
            }
        } else {
            let mut a = [0; 2];
            for (&w, &z) in row.iter().zip(&coeff) {
                accumulate(&mut a, z, i64::from(w))
            }
            v[i] = a;
        }
    }
    let mut v: Vec<E> = v.into_iter().map(lift).collect();
    // Row projection for the final opening uses the actual physical tiles.
    if !transpose {
        for (k, d) in model.c.correction(tile) {
            v[k / K] += scale(x[k % K], i64::from(d));
        }
    }
    v
}

fn coordinates(tr: &Trace, read: &Read) -> Vec<E> {
    match &read.input {
        Input::Known(x) => x.clone(),
        Input::Direction(id, r) => transpose_sum(&tr.stages[*id].h, r),
        Input::Values(b, tags) => {
            let v = &tr.blocks[b / 2].y[3];
            let mut a = vec![[0; 2]; K];
            for (t, row) in v.as_chunks::<K>().0.iter().enumerate() {
                for h in 0..8 {
                    let f = words(tags[t * 8 + h]);
                    let off = (b % 2 * 4 + h / 2) * 128;
                    for j in 0..128 {
                        accumulate(&mut a[h * 128 + j], f, i64::from(row[off + j]))
                    }
                }
            }
            a.into_iter().map(lift).collect()
        }
    }
}
fn project_read(tr: &Trace, m: &Model, read: &Read) -> Vec<E> {
    let x = coordinates(tr, read);
    if matches!(read.input, Input::Values(..)) {
        return x;
    }
    let mut out = projection(m, read.tile, &x, false);
    if let Some(z) = read.mix {
        let a = projection(m, read.tile + 3, &x, false);
        for (y, x) in out.iter_mut().zip(a) {
            *y += z * x;
        }
    }
    out
}
fn row_values(terms: &[Term], m: &Model, t: &Trace) -> Vec<Vec<[E; 3]>> {
    terms
        .par_iter()
        .map(|term| {
            let a = project_read(t, m, &term.lhs);
            let b = term
                .rhs
                .as_ref()
                .map_or_else(|| vec![E::one(); K], |r| project_read(t, m, r));
            (0..K).map(|i| [a[i], b[i], term.beta[i]]).collect()
        })
        .collect()
}

fn row_endpoint(f: &mut Linear, read: &Read, r: &[E], tag: E, target: E) {
    let Input::Values(b, weights) = &read.input else {
        unreachable!()
    };
    f.goal += tag * target;
    for parity in 0..2 {
        let mut a = vec![E::zero(); weights.len()];
        let mut col = vec![E::zero(); K];
        for h in 0..4 {
            let src = h * 2 + parity;
            let dst = b % 2 * 4 + h;
            for (v, w) in a
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(weights.as_chunks::<8>().0.iter())
            {
                v[dst] = w[src] * tag;
            }
            col[dst * 128..][..128].copy_from_slice(&r[src * 128..][..128])
        }
        f.rank(Y + b / 2 * 4 + 3, a, col)
    }
}

fn adjusted(c: &Constants, row: &[E], matrix: &[Vec<E>], tile: usize, j: usize) -> E {
    let mut v = matrix[tile][j];
    for (k, d) in c.correction(tile) {
        if k % K == j {
            v += scale(row[k / K], i64::from(d))
        }
    }
    v
}

pub fn finish(
    io: &mut Wire,
    f: &mut Linear,
    c: &Constants,
    terms: &[Term],
    source: Option<(&Model, &Trace)>,
) -> Result<Query> {
    let pairs = source
        .map(|(m, t)| row_values(terms, m, t))
        .unwrap_or_default();
    let share = io.field(batch::total(&pairs))?;
    f.goal -= share;
    let rows = batch::reduce(io, terms.len(), 10, share, pairs)?;
    let r = eq(&rows.point);
    let tags = io.draw(terms.len() * 2);
    let mut reads = vec![];
    let mut target = E::zero();
    for (i, (term, &[a, b, coef])) in terms.iter().zip(&rows.values).enumerate() {
        check(dot(&term.beta, &r) == coef, "model row selector")?;
        if matches!(term.lhs.input, Input::Values(..)) {
            row_endpoint(f, &term.lhs, &r, tags[2 * i], a);
        } else {
            reads.push((&term.lhs, tags[2 * i]));
            target += tags[2 * i] * a
        }
        if let Some(d) = &term.rhs {
            reads.push((d, tags[2 * i + 1]));
            target += tags[2 * i + 1] * b
        } else {
            check(b == E::one(), "model row constant")?;
        }
    }
    let mut matrix = vec![];
    let mut pairs = vec![];
    if let Some((m, t)) = source {
        matrix = (0..M)
            .into_par_iter()
            .map(|tile| projection(m, tile, &r, true))
            .collect();
        pairs = reads
            .par_iter()
            .map(|&(read, tag)| {
                let x = coordinates(t, read);
                let s = c.shift(read.tile);
                let w = read.tile;
                (0..K)
                    .map(|j| {
                        let mut y = adjusted(c, &r, &matrix, w, j);
                        if let Some(z) = read.mix {
                            y += z * adjusted(c, &r, &matrix, w + 3, j)
                        }
                        [y, x[j], scale(tag, 1 << s.map_or(0, |a| a[j]))]
                    })
                    .collect()
            })
            .collect()
    }
    let cols = batch::reduce(io, reads.len(), 10, target, pairs)?;
    let q = eq(&cols.point);
    let mut values = vec![E::zero(); M];
    if io.author {
        for (x, a) in values.iter_mut().zip(&matrix) {
            *x = dot(a, &q)
        }
    }
    io.fields(&mut values)?;
    let mut logical = values.clone();
    for &(i, d) in &c.corrections {
        logical[i / TILE] += scale(r[i / K % K] * q[i % K], i64::from(d))
    }
    let mix = io.draw(reads.len());
    for (((read, tag), &[w, v, s]), z) in reads.iter().zip(&cols.values).zip(mix) {
        let tile = read.tile;
        let mut wr = logical[tile];
        if let Some(eta) = read.mix {
            wr += eta * logical[tile + 3];
        }
        check(w == wr, "matrix opening claim")?;
        let weight = if let Some(shifts) = c.shift(tile) {
            q.iter()
                .zip(shifts)
                .fold(E::zero(), |a, (&b, &x)| a + scale(b, 1 << x))
        } else {
            E::one()
        };
        check(s == *tag * weight, "column shifts")?;
        match &read.input {
            Input::Known(y) => check(dot(y, &q) == v, "public channel")?,
            Input::Direction(h, time) => {
                f.goal += z * v;
                f.rank(*h, scaled(time, z), q.clone());
            }
            _ => unreachable!(),
        }
    }
    let mut point = cols.point;
    point.extend(rows.point);
    Ok(Query { point, values })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_integer_projection() {
        let x: Vec<_> = (0..7 * K).map(|i| (i as i32 - 687) * 200).collect();
        let r: Vec<_> = (0..7)
            .map(|i| E::new(signed(i - 9), signed(i * i - 5)))
            .collect();
        let y = transpose_sum(&x, &r);
        for i in 0..K {
            assert_eq!(
                y[i],
                r.iter().enumerate().fold(E::zero(), |a, (j, &b)| a + scale(
                    b,
                    i64::from(x[j * K + i])
                ))
            )
        }
    }
}
