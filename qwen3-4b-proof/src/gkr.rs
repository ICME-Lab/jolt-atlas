//! Pair projections use both inherited endpoints. See F4365–F4374.
use crate::{
    check,
    wire::{eq, line, Wire},
    Result,
};
use jolt_field::{Field, One, Zero};
use qwen3_akita::E;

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

fn advance(x: E, r: E, u: E, z: E, a: E, b: E) -> (E, E) {
    let (h, t) = if x.is_zero() {
        (E::one(), E::one() - r)
    } else {
        (x, r)
    };
    let scale = b * h;
    (
        t * a + (h - t) * b * u + scale * r * (r - E::one()) * z,
        scale,
    )
}

fn siblings<const D: usize>(io: &mut Wire) -> Result<[[E; D]; 2]> {
    let mut pair = [[E::zero(); D]; 2];
    io.fields(pair.as_flattened_mut())?;
    Ok(pair)
}

// Both endpoints are already fixed before the first draw. All
// coordinates after the first use the one endpoint selected on device.
fn weighted<const D: usize>(
    io: &mut Wire,
    point: &[E],
    inherited: [E; 2],
    tag: E,
    offset: E,
) -> Result<(Vec<E>, [[E; D]; 2])> {
    check(!point.is_empty(), "weighted depth")?;
    let z = io.field()?;
    let t = io.coin();
    let mut a = line(inherited[0], inherited[1], t) + t * (t - E::one()) * z;
    let mut b = E::one();
    let mut next = Vec::with_capacity(point.len() + 1);
    next.push(t);
    for &x in &point[1..] {
        let u = io.field()?;
        let z = io.field()?;
        let r = io.coin();
        (a, b) = advance(x, r, u, z, a, b);
        next.push(r);
    }
    let [l, r] = siblings(io)?;
    check(
        !b.is_zero() && a == b * (mix(merge(l, r), tag) + offset),
        "weighted terminal",
    )?;
    Ok((next, [l, r]))
}

// F4371. The roots are already certified in both trials.
fn split_roots(roots: &[E], x: &[E]) -> [E; 2] {
    let mut pair = [E::zero(); 2];
    for (p, w) in roots.as_chunks::<2>().0.iter().zip(eq(&x[1..])) {
        pair[0] += w * p[0];
        pair[1] += w * p[1];
    }
    pair
}

fn walk(
    io: &mut Wire,
    layers: usize,
    mut point: Vec<E>,
    mut endpoints: [E; 2],
) -> Result<(Vec<E>, [E; 2])> {
    for _ in 0..layers {
        let (mut r, [[l], [h]]) = weighted(io, &point, endpoints, E::zero(), E::zero())?;
        r.insert(0, io.coin());
        point = r;
        endpoints = [l, h];
    }
    Ok((point, endpoints))
}

fn fraction_end(io: &mut Wire, p: E, bits: usize, root: [E; 2]) -> Result<MixedEnd> {
    check(bits >= 2, "fraction depth")?;
    // Depth zero still consumes both complete unprojected children.
    let first = io.coin();
    let mut pair = siblings::<2>(io)?;
    check(
        mix(root, first) == mix(merge(pair[0], pair[1]), first),
        "weighted root",
    )?;
    let mut point = vec![io.coin()];
    for _ in 1..bits - 1 {
        let tag = io.coin();
        let inherited = pair.map(|t| mix(t, tag));
        (point, pair) = weighted(io, &point, inherited, tag, E::zero())?;
        point.insert(0, io.coin());
    }
    // F5567–F5569. Fix both cross products before t.
    let cross = io.take(2)?;
    let t = io.coin();
    let inherited = std::array::from_fn(|j| pair[j][1] + t * (pair[j][0] + t * cross[j]));
    let (mut x, [[l], [h]]) = weighted::<1>(io, &point, inherited, E::zero(), E::zero())?;
    x.insert(0, io.coin());
    let difference = p - line(l, h, x[0]);
    Ok(MixedEnd { x, difference, t })
}

pub struct End {
    pub x: Vec<E>,
    pub v: E,
}
pub struct MixedEnd {
    pub x: Vec<E>,
    pub difference: E,
    pub t: E,
}

pub fn range_tree(io: &mut Wire, pole: E, bits: usize) -> Result<([E; 2], End)> {
    let mut roots = [E::zero(); 2];
    io.fields(&mut roots)?;
    let r = io.coin();
    let (x, [l, h]) = walk(io, bits - 1, vec![r], roots)?;
    let v = pole - line(l, h, x[0]);
    Ok((roots, End { x, v }))
}
pub fn fraction_tree(io: &mut Wire, p: E, bits: usize) -> Result<(E, MixedEnd)> {
    let mut root = [E::zero(); 2];
    io.fields(&mut root)?;
    let total = root[0] * root[1].inverse().ok_or("occurrence pole")?;
    Ok((total, fraction_end(io, p, bits, root)?))
}
pub fn count_tree(io: &mut Wire, width: usize) -> Result<(Vec<E>, End)> {
    let roots = io.take(64)?;
    let q = io.draw(6);
    let ends = split_roots(&roots, &q);
    let (x, [l, h]) = walk(io, width, q, ends)?;
    let v = line(l, h, x[0]);
    Ok((roots, End { x, v }))
}
pub fn pow(mut x: E, mut n: u64) -> E {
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
    use crate::wire::{dot, num};
    #[test]
    fn weighted_coordinates() {
        let a = num(7);
        let b = num(29);
        let c = num(-9);
        let h = num(47);
        let q = num(5);
        for (x, r) in [
            (0, num(0)),
            (0, num(9)),
            (1, num(1)),
            (1, num(13)),
            (2, num(3).inverse().unwrap()),
            (-3, num(-11)),
        ] {
            let x = num(x);
            let u = if x.is_zero() { b } else { a };
            let (top, den) = advance(x, r, u + h, c, q * (line(a, b, x) + h), q);
            assert!(!den.is_zero());
            assert_eq!(top, den * (line(a, b, r) + h + r * (r - E::one()) * c));
        }
    }
    #[test]
    fn full_count_roots() {
        for b in 4..=8 {
            let roots: Vec<_> = (0..1 << b).map(|i| num(i * i - 41)).collect();
            for bit in [0, 1, -2, 3] {
                let mut point: Vec<_> = (0..b).map(|i| num(i + 5)).collect();
                point[0] = num(bit);
                let [l, h] = split_roots(&roots, &point);
                assert_eq!(line(l, h, point[0]), dot(&roots, &eq(&point)));
            }
        }
    }
}
