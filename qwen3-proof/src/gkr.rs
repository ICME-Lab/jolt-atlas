//! Product and logarithmic-derivative checks. A layer either multiplies
//! scalars or adds two fractions without division. The only leaf outputs
//! are multilinear queries on the original keys and weights.
use crate::{
    check,
    pcs::E,
    wire::{eq, line, num, Wire},
    Result,
};
use jolt_field::{Field, One, Zero};
use rayon::prelude::*;

pub fn add<const D: usize>(mut a: [E; D], b: [E; D]) -> [E; D] {
    for i in 0..D {
        a[i] += b[i]
    }
    a
}
fn blend<const D: usize>(a: [E; D], b: [E; D], r: E) -> [E; D] {
    std::array::from_fn(|i| line(a[i], b[i], r))
}
fn merge<const D: usize>(a: [E; D], b: [E; D]) -> [E; D] {
    let mut v = [E::zero(); D];
    if D == 1 {
        v[0] = a[0] * b[0]
    } else {
        v[0] = a[0] * b[1] + a[1] * b[0];
        v[1] = a[1] * b[1]
    }
    v
}
pub(crate) fn mix<const D: usize>(x: [E; D], tag: E) -> E {
    if D == 1 {
        x[0]
    } else {
        x[0] + tag * x[1]
    }
}

pub fn fold<const D: usize>(v: &mut Vec<[E; D]>, r: E) {
    if v.len() < 8192 {
        let n = v.len() / 2;
        for i in 0..n {
            v[i] = blend(v[2 * i], v[2 * i + 1], r)
        }
        v.truncate(n)
    } else {
        *v = v
            .par_chunks_exact(2)
            .with_min_len(1024)
            .map(|p| blend(p[0], p[1], r))
            .collect()
    }
}
pub fn reduce_pairs<const D: usize>(a: &[E; D], b: &[E; D]) -> [E; 3] {
    let x = a[0] * a[1];
    let da = b[0] - a[0];
    let db = b[1] - a[1];
    let z = da * db;
    if D == 2 {
        [x, z, E::zero()]
    } else {
        let y = b[0] * b[1] - x - z;
        let dc = b[2] - a[2];
        [x * a[2], z * a[2] + dc * y, z * dc]
    }
}
pub fn message<const D: usize>(v: &[[E; D]]) -> [E; 3] {
    if v.len() < 8192 {
        v.as_chunks::<2>()
            .0
            .iter()
            .fold([E::zero(); 3], |s, a| add(s, reduce_pairs(&a[0], &a[1])))
    } else {
        v.par_chunks_exact(2)
            .with_min_len(1024)
            .map(|a| reduce_pairs(&a[0], &a[1]))
            .reduce(|| [E::zero(); 3], add)
    }
}

fn layer<const D: usize>(
    io: &mut Wire,
    point: &[E],
    claim: E,
    tag: E,
    values: Vec<[[E; D]; 2]>,
) -> Result<(Vec<E>, [[E; D]; 2])> {
    suffix(io, point, claim, tag, values, E::one())
}
pub(crate) fn suffix<const D: usize>(
    io: &mut Wire,
    point: &[E],
    mut claim: E,
    tag: E,
    mut values: Vec<[[E; D]; 2]>,
    mut prefix: E,
) -> Result<(Vec<E>, [[E; D]; 2])> {
    let mut r = vec![];
    for (j, &u) in point.iter().enumerate() {
        let mut msg = [E::zero(); 3];
        if io.author {
            let suffix = eq(&point[j + 1..]);
            let sums = values
                .par_chunks_exact(2)
                .with_min_len(512)
                .zip(&suffix)
                .map(|(v, &w)| {
                    let [a, b] = v[0];
                    let [c, d] = v[1];
                    let da = std::array::from_fn(|k| c[k] - a[k]);
                    let db = std::array::from_fn(|k| d[k] - b[k]);
                    [
                        w * mix(merge(a, b), tag),
                        w * mix(merge(c, d), tag),
                        w * mix(merge::<D>(da, db), tag),
                    ]
                })
                .reduce(|| [E::zero(); 3], add);
            let [x, y, z] = sums;
            let a = (E::one() - u) * prefix;
            let b = u * prefix - a;
            msg = [a * x, a * z + b * (y - x - z), b * z];
        }
        let x = io.round(&mut claim, msg, 3)?;
        if io.author {
            for k in 0..values.len() / 2 {
                values[k] = [
                    blend(values[2 * k][0], values[2 * k + 1][0], x),
                    blend(values[2 * k][1], values[2 * k + 1][1], x),
                ];
            }
            values.truncate(values.len() / 2);
        }
        r.push(x);
        prefix *= line(E::one() - u, u, x);
    }
    let mut ends = values.first().copied().unwrap_or([[E::zero(); D]; 2]);
    for e in &mut ends {
        io.fields(e)?
    }
    check(
        claim == prefix * mix(merge(ends[0], ends[1]), tag),
        "tree descent",
    )?;
    Ok((r, ends))
}

fn tree<const D: usize>(leaves: Vec<[E; D]>, roots: usize) -> Vec<Vec<[E; D]>> {
    let mut v = vec![leaves];
    while v.last().unwrap().len() > roots {
        let next = v
            .last()
            .unwrap()
            .par_chunks_exact(2)
            .with_min_len(2048)
            .map(|p| merge(p[0], p[1]))
            .collect();
        v.push(next);
    }
    v
}

fn descend<const D: usize>(
    io: &mut Wire,
    levels: &mut Vec<Vec<[E; D]>>,
    bits: usize,
    mut point: Vec<E>,
    mut claim: [E; D],
) -> Result<(Vec<E>, [E; D])> {
    for _ in 0..bits {
        let tag = if D == 1 { E::zero() } else { io.coin() };
        let leaves = levels.pop().unwrap_or_default();
        let pairs = leaves.as_chunks::<2>().0.to_vec();
        drop(leaves);
        let (r, ends) = layer(io, &point, mix(claim, tag), tag, pairs)?;
        let x = io.coin();
        claim = blend(ends[0], ends[1], x);
        point.clear();
        point.push(x);
        point.extend(r);
    }
    Ok((point, claim))
}

#[derive(Debug, Clone)]
pub struct End {
    pub x: Vec<E>,
    pub v: E,
}
/// Products at two independent poles share all address checks.
pub fn range_tree(io: &mut Wire, z: [E; 2], bits: usize, words: &[u16]) -> Result<([E; 2], End)> {
    let mut levels = vec![];
    #[cfg(feature = "cuda")]
    if io.author && crate::cuda::enabled() {
        return crate::cuda::range(io, z, bits, words);
    }
    let mut roots = [E::zero(); 2];
    if io.author {
        check(words.len() == 1 << bits, "word layout")?;
        let n = words.len();
        let leaves = (0..2 * n)
            .into_par_iter()
            .map(|i| [z[i / n] - num(i64::from(words[i % n]))])
            .collect();
        levels = tree(leaves, 2);
        let pair = levels.pop().unwrap();
        roots = [pair[0][0], pair[1][0]];
    }
    io.fields(&mut roots)?;
    let tag = io.coin();
    let (mut x, v) = descend(
        io,
        &mut levels,
        bits,
        vec![tag],
        [line(roots[0], roots[1], tag)],
    )?;
    let r = x.pop().unwrap();
    Ok((
        roots,
        End {
            x,
            v: line(z[0], z[1], r) - v[0],
        },
    ))
}

#[derive(Clone, Copy)]
pub struct Poles {
    pub a: E,
    pub b: E,
    pub c: E,
}
impl Poles {
    pub fn draw(io: &mut Wire) -> Self {
        let a = io.coin();
        let b = io.coin();
        let c = line(a, b, io.coin());
        Self { a, b, c }
    }
    pub fn pair(self, key: E, w: E) -> [E; 2] {
        [(self.c - key) * w, (self.a - key) * (self.b - key)]
    }
    fn factors(self, key: E, w: E, tag: E) -> [[E; 1]; 2] {
        [[self.c - key], [w + tag * (self.a + self.b - self.c - key)]]
    }
}
pub struct MixedEnd {
    pub x: Vec<E>,
    pub key: E,
    pub weight: E,
}
pub fn fraction_tree(
    io: &mut Wire,
    p: Poles,
    bits: usize,
    sites: &[[E; 2]],
) -> Result<(E, MixedEnd)> {
    let mut levels = vec![];
    #[cfg(feature = "cuda")]
    if io.author && crate::cuda::enabled() {
        return crate::cuda::fraction(io, p, bits, sites);
    }
    let mut root = [E::zero(); 2];
    if io.author {
        check(sites.len() == 1 << bits, "fraction layout")?;
        let leaves = sites.par_iter().map(|&[g, w]| p.pair(g, w)).collect();
        levels = tree(leaves, 1);
        root = levels.pop().unwrap()[0];
    }
    io.fields(&mut root)?;
    let total = root[0] * root[1].inverse().ok_or("pole on occurrence")?;
    let (point, v) = descend(io, &mut levels, bits, vec![], root)?;
    let tag = io.coin();
    // N+tag*D is one product plus a constant. Recover both address
    // and occurrence weight from the two terminal factors.
    let claim = mix(v, tag) - tag * (p.a - p.c) * (p.b - p.c);
    let pairs = sites
        .par_iter()
        .map(|&[g, w]| p.factors(g, w, tag))
        .collect();
    let (x, [[a], [b]]) = layer(io, &point, claim, E::zero(), pairs)?;
    let key = p.c - a;
    let weight = b - tag * (p.a + p.b - p.c - key);
    Ok((total, MixedEnd { x, key, weight }))
}

pub fn pow(mut x: E, mut n: u32) -> E {
    let mut p = E::one();
    while n > 0 {
        if n & 1 == 1 {
            p *= x;
        }
        x *= x;
        n >>= 1;
    }
    p
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::dot;
    #[test]
    fn two_poles() {
        let words: Vec<u16> = (0..128)
            .map(|i| ((i * 7331 + 729) % 65536) as u16)
            .collect();
        let mut io = Wire::new("pin", b"req", None).unwrap();
        let z = [io.coin(), io.coin()];
        let (roots, r) = range_tree(&mut io, z, 7, &words).unwrap();
        let g: Vec<_> = words.iter().map(|&v| num(i64::from(v))).collect();
        assert_eq!(dot(&eq(&r.x), &g), r.v);
        for j in 0..2 {
            assert_eq!(roots[j], g.iter().fold(E::one(), |p, &v| p * (z[j] - v)));
        }
        let poles = Poles::draw(&mut io);
        let w: Vec<_> = (0..128).map(|i| num(i - 5)).collect();
        let sites: Vec<_> = g.iter().zip(&w).map(|(&x, &y)| [x, y]).collect();
        let (v, s) = fraction_tree(&mut io, poles, 7, &sites).unwrap();
        assert_eq!(dot(&eq(&s.x), &g), s.key);
        assert_eq!(dot(&eq(&s.x), &w), s.weight);
        assert_eq!(
            v,
            sites.iter().fold(E::zero(), |a, &[g, w]| {
                let [n, d] = poles.pair(g, w);
                a + n * d.inverse().unwrap()
            })
        );
        let mut io = Wire::new("pin", b"req", Some(io.finish().unwrap())).unwrap();
        assert_eq!([io.coin(), io.coin()], z);
        let (r1, r2) = range_tree(&mut io, z, 7, &[]).unwrap();
        assert_eq!(r1, roots);
        assert_eq!(r2.v, r.v);
        let p = Poles::draw(&mut io);
        assert_eq!(fraction_tree(&mut io, p, 7, &[]).unwrap().0, v);
        io.finish().unwrap();
    }
}
