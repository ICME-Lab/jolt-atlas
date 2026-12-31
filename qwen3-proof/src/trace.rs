//! Public row certificates and exact short trace coordinates.
//! All variable-length lists are sent before the application challenges.
use crate::{arithmetic::*, check, forward::Trace, model::*, policy::Request, wire::Wire, Result};

pub const STAGES: usize = 2 * L + 1;
pub const H: usize = 0;
pub const U: usize = STAGES;
pub const LO: usize = U + STAGES;
pub const Y: usize = LO + STAGES;
pub const ROT: usize = Y + 4 * L;
pub const HIGH: usize = ROT + 3 * L;
pub const PLANES: usize = HIGH + 3 * L;

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub live: usize,
    pub n: usize,
}
impl Shape {
    pub fn new(r: &Request) -> Self {
        Self {
            live: r.live(),
            n: r.live().next_power_of_two().max(16),
        }
    }
    pub fn size(self) -> usize {
        self.n * K
    }
    pub fn vars(self) -> usize {
        self.size().ilog2() as usize
    }
}

#[derive(Clone, Debug)]
pub struct Dir {
    pub p: Ladder,
    pub norm: i64,
    pub cross: i64,
    pub improvement: i64,
    pub jumps: Vec<(usize, i64)>,
}
impl Dir {
    fn from_row(stage: usize, d: i64, h: &[i32], x: &[i64]) -> Self {
        let p = ladder(d);
        let norm = h.iter().map(|&v| i64::from(v).pow(2)).sum();
        let cross = h
            .iter()
            .zip(x)
            .map(|(&v, &x)| i64::from(v) * (x - d * i64::from(v)))
            .sum();
        let mut improvement = 0;
        let mut jumps = vec![];
        if p.a > 0
            && score(
                p.a,
                r(stage),
                norm,
                i128::from(d) * i128::from(norm) + i128::from(cross),
            ) <= 0
        {
            for (i, (&v, &x)) in h.iter().zip(x).enumerate() {
                let q = i64::from(v);
                let j = rn(x, p.a) - q;
                if j != 0 {
                    jumps.push((i, j));
                    improvement += 2 * j * (x - p.a * q) - p.a * j * j;
                }
            }
        }
        Self {
            p,
            norm,
            cross,
            improvement,
            jumps,
        }
    }
    fn check(&self, s: usize) -> Result<()> {
        let p = self.p;
        check(
            p.d >= B && p.d < (1 << 40) && ladder(p.d) == p,
            "unregistered ladder point",
        )?;
        check(
            self.norm >= 0
                && i128::from(self.norm) <= sq(bound(s))
                && self.cross.unsigned_abs() < (1 << 61),
            "direction energy",
        )?;
        let dot = i128::from(p.d) * i128::from(self.norm) + i128::from(self.cross);
        check(
            score(p.d, r(s), self.norm, dot) <= 0,
            "passing direction score",
        )?;
        let prior = score(p.a, r(s), self.norm, dot);
        check(
            self.improvement >= 0
                && self.improvement < (1 << 60)
                && prior + i128::from(p.a) * i128::from(self.improvement) > 0,
            "predecessor direction score",
        )?;
        check(
            (self.jumps.is_empty() == (self.improvement == 0))
                && ((prior > 0) == self.jumps.is_empty())
                && self.jumps.len() <= 64
                && self.jumps.windows(2).all(|w| w[0].0 < w[1].0)
                && self
                    .jumps
                    .iter()
                    .all(|&(j, v)| j < K && matches!(v, -2 | -1 | 1 | 2)),
            "predecessor support",
        )
    }
    pub fn digits(&self, x: i64, h: i32) -> (i64, i64) {
        let p = self.p;
        let w = x - p.d * i64::from(h) + p.d / 2;
        let u = if p.c == 0 {
            0
        } else {
            (w / p.c).min((1 << p.k) - 1)
        };
        (u, w - u * p.c)
    }
    pub fn upper(&self) -> i64 {
        B.min(1 << self.p.k)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Root {
    pub norm: i64,
    pub d: i64,
    pub stride: i64,
    pub upper: i64,
}
impl Root {
    pub fn new(norm: i64) -> Result<Self> {
        check((0..1 << 56).contains(&norm), "head energy")?;
        let z = (32 * norm + 4295).isqrt() * 128;
        check(z <= 1 + 65535 * 32768, "head denominator")?;
        let d = shaped(norm);
        if z < B {
            return Ok(Self {
                norm,
                d,
                stride: 0,
                upper: 1,
            });
        }
        let mut q = ((z - 2) / (B - 1)).max(1);
        for s in [1, 2, 4, 8] {
            q |= q >> s;
        }
        let stride = (d - B) / q;
        check(
            (1..=B).contains(&stride) && d == B + q * stride && q < B,
            "head lattice",
        )?;
        Ok(Self {
            norm,
            d,
            stride,
            upper: q + 1,
        })
    }
    pub fn digits(self, residual: i64) -> (i64, i64) {
        let w = residual + self.d / 2;
        let hi = if self.stride == 0 {
            0
        } else {
            (w / self.stride).min(self.upper - 1)
        };
        (hi, w - hi * self.stride)
    }
    pub fn width(self) -> i64 {
        self.d.min(B)
    }
}

pub struct Advice {
    pub shape: Shape,
    pub dirs: Vec<Dir>,
    pub roots: Vec<Root>,
    pub rows: Vec<Row>,
    pub final_h: Vec<i16>,
    /// Public high multiples of 2^16, in increasing order within each plane.
    pub extra: Vec<Vec<(usize, i64)>>,
}
impl Advice {
    pub fn dir(&self, s: usize, t: usize) -> &Dir {
        &self.dirs[s * self.shape.live + t]
    }
    pub fn root(&self, b: usize, t: usize, h: usize) -> Root {
        self.roots[(b * self.shape.live + t) * 8 + h]
    }
    pub fn row(&self, l: usize, t: usize, h: usize) -> Row {
        self.rows[((2 * l + h / 8) * self.shape.live + t) * 8 + h % 8]
    }
    pub fn exchange(io: &mut Wire, req: &Request, tr: Option<&Trace>) -> Result<Self> {
        let shape = Shape::new(req);
        let t = shape.live;
        let mut dirs = Vec::with_capacity(t * STAGES);
        let mut extra = vec![vec![]; PLANES];
        let mut roots = Vec::with_capacity(t * L * 24);
        let mut rows = Vec::with_capacity(t * L * 16);
        let mut final_h = vec![];
        for s in 0..STAGES {
            for j in 0..t {
                let source = tr.map(|tr| {
                    let a = &tr.stages[s];
                    Dir::from_row(s, a.d[j], &a.h[j * K..][..K], &a.x[j * K..][..K])
                });
                let d = word(io, source.as_ref().map_or(0, |x| x.p.d))?;
                check((B..1 << 40).contains(&d), "direction denominator")?;
                let p = ladder(d);
                check(p.d == d, "between ladder points")?;
                let norm = i64::from(io.u32(source.as_ref().map_or(0, |a| a.norm as u32))?);
                let cross = word(io, source.as_ref().map_or(0, |a| a.cross))?;
                let count = byte(io, source.as_ref().map_or(0, |a| a.jumps.len() as u8))? as usize;
                check(count <= 64, "predecessor correction count")?;
                let mut jumps = Vec::with_capacity(count);
                let mut improvement = 0;
                if count > 0 {
                    improvement = word(io, source.as_ref().map_or(0, |a| a.improvement))?;
                    for i in 0..count {
                        let (k, v) = source.as_ref().map_or((0, 0), |a| a.jumps[i]);
                        let k = short(io, k as u16)?;
                        let v = byte(io, v as u8)? as i8;
                        jumps.push((k as usize, i64::from(v)))
                    }
                }
                let row = Dir {
                    p,
                    norm,
                    cross,
                    improvement,
                    jumps,
                };
                row.check(s)?;
                if row.p.k > 16 {
                    let mut high = [0u8; K];
                    if let Some(tr) = tr {
                        let a = &tr.stages[s];
                        for (i, z) in high.iter_mut().enumerate() {
                            let pos = j * K + i;
                            *z = (row.digits(a.x[pos], a.h[pos]).0 >> 16).try_into()?;
                        }
                    }
                    for (i, &v) in io.fixed(K, &high)?.iter().enumerate() {
                        check(i64::from(v) < 1 << (row.p.k - 16), "wide direction digit")?;
                        if v > 0 {
                            extra[U + s].push((j * K + i, i64::from(v) * B));
                        }
                    }
                }
                dirs.push(row)
            }
        }
        for l in 0..L {
            for b in 0..4 {
                let mut fixes = vec![];
                if let Some(tr) = tr {
                    for (i, &v) in tr.blocks[l].y[b].iter().enumerate() {
                        let h = (i64::from(v) + B / 2) >> 16;
                        if h != 0 {
                            fixes.push((i, h));
                        }
                    }
                }
                let count = io.u32(fixes.len().try_into()?)? as usize;
                check(count <= K * t, "QKV corrections")?;
                let dst = &mut extra[Y + 4 * l + b];
                for j in 0..count {
                    let (i, v) = fixes.get(j).copied().unwrap_or_default();
                    let pos = io.u32(i as u32)? as usize;
                    let value = i64::from(byte(io, v as u8)? as i8);
                    check(
                        pos < K * t
                            && value != 0
                            && value.abs() <= 32
                            && dst.last().is_none_or(|&(k, _)| pos > k),
                        "QKV corrections",
                    )?;
                    dst.push((pos, value * B))
                }
                if b == 3 {
                    continue;
                }
                for i in 0..8 * t {
                    let s = tr.map_or(0, |tr| {
                        tr.blocks[l].y[b][128 * i..][..128]
                            .iter()
                            .map(|&x| i64::from(x).pow(2))
                            .sum()
                    });
                    roots.push(Root::new(word(io, s)?)?);
                }
            }
            for j in 0..16 * t {
                let a = tr.map_or(Row::default(), |tr| tr.blocks[l].rows[j]);
                let shift = i64::from(io.u32(a.shift as u32)? as i32);
                let total = i64::from(short(io, a.total as u16)?);
                let predecessor = i64::from(io.u32(a.predecessor as u32)?);
                check(
                    total <= MASS && predecessor > MASS && predecessor <= (MASS + 1) * (t as i64),
                    "attention crossing",
                )?;
                rows.push(Row {
                    shift,
                    total,
                    predecessor,
                })
            }
        }
        let mut bytes = Vec::new();
        if let Some(tr) = tr {
            for &v in &tr.stages[STAGES - 1].h[(req.prompt.len() - 1) * K..] {
                bytes.extend_from_slice(&i16::try_from(v)?.to_le_bytes())
            }
        }
        for &b in io
            .fixed(req.response.len() * K * 2, &bytes)?
            .as_chunks::<2>()
            .0
        {
            final_h.push(i16::from_le_bytes(b))
        }
        Ok(Self {
            shape,
            dirs,
            extra,
            roots,
            rows,
            final_h,
        })
    }
}
pub fn byte(io: &mut Wire, a: u8) -> Result<u8> {
    Ok(io.fixed(1, &[a])?[0])
}
fn short(io: &mut Wire, a: u16) -> Result<u16> {
    Ok(u16::from_le_bytes(
        io.fixed(2, &a.to_le_bytes())?.try_into()?,
    ))
}
pub fn word(io: &mut Wire, a: i64) -> Result<i64> {
    Ok(i64::from_le_bytes(
        io.fixed(8, &a.to_le_bytes())?.try_into()?,
    ))
}

pub fn numerator(c: &Constants, l: usize, t: usize, key: bool, y: &[i32], i: usize) -> i64 {
    let g = &c.heads[(l * 2 + usize::from(key)) * 128..];
    let p = &c.phases[t * 128..];
    let a = i64::from(g[i]) * i64::from(y[i]);
    let b = i64::from(g[i ^ 64]) * i64::from(y[i ^ 64]);
    a * i64::from(p[i % 64]) + b * i64::from(p[64 + i % 64]) * if i < 64 { -1 } else { 1 }
}

pub fn center(id: usize) -> i64 {
    if (U..Y).contains(&id) || id >= HIGH {
        B / 2
    } else {
        0
    }
}
pub fn planes(c: &Constants, p: &Advice, tr: &Trace) -> Result<Vec<Vec<i16>>> {
    let t = p.shape.live;
    let mut data = vec![vec![0i16; p.shape.size()]; PLANES];
    for (s, a) in tr.stages.iter().enumerate() {
        for j in 0..t {
            let dir = p.dir(s, j);
            for (col, &x) in a.x[j * K..][..K].iter().enumerate() {
                let i = j * K + col;
                let (u, v) = dir.digits(x, a.h[i]);
                data[H + s][i] = a.h[i].try_into()?;
                data[U + s][i] = ((u % B) - B / 2).try_into()?;
                data[LO + s][i] = (v - B / 2).try_into()?;
            }
        }
    }
    for (l, a) in tr.blocks.iter().enumerate() {
        for j in 0..4 {
            for (v, &y) in data[Y + l * 4 + j].iter_mut().zip(&a.y[j]) {
                *v = y as i16;
            }
            if j == 3 {
                continue;
            }
            let b = l * 3 + j;
            data[ROT + b][..t * K].copy_from_slice(&a.rot[j]);
            for (k, y) in a.y[j].as_chunks::<128>().0.iter().enumerate() {
                let root = p.roots[b * t * 8 + k];
                for i in 0..128 {
                    let z = numerator(c, l, k / 8, j == 2, y, i);
                    let v = i64::from(a.rot[j][k * 128 + i]);
                    let (u, lo) = root.digits(z - root.d * v);
                    check((0..root.width()).contains(&lo), "head remainder")?;
                    data[HIGH + b][k * 128 + i] = (u - B / 2).try_into()?;
                }
            }
        }
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shaped_interval() {
        for s in [0, 1, 1000, 9000, 1 << 18, 1 << 26, 1 << 30, 1 << 40] {
            let root = Root::new(s).unwrap();
            assert_eq!((root.upper - 1) * root.stride + root.width(), root.d);
            for residual in [-root.d / 2, 0, (root.d - 1) / 2] {
                let (a, b) = root.digits(residual);
                assert!((0..root.upper).contains(&a) && (0..root.width()).contains(&b));
                assert_eq!(root.stride * a + b, residual + root.d / 2);
            }
        }
    }
    #[test]
    fn crossing_rejects_wrong_grid_and_energy() {
        let mut h = [0; K];
        let x = [1 << 27; K];
        let d = direction(0, &x, &mut h).unwrap();
        let v = Dir::from_row(0, d, &h, &x);
        v.check(0).unwrap();
        let mut bad = v.clone();
        bad.p.d += 1;
        assert!(bad.check(0).is_err());
        let mut bad = v;
        bad.norm = 1 << 40;
        assert!(bad.check(0).is_err());
    }
}
