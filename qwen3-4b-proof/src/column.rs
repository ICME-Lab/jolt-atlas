//! Project a signed histogram into the final occurrence slab. The public
//! part uses a run prefix. Only the last 14 slices need trace reads.
use crate::{
    linear::Linear,
    model::*,
    ranges::mark,
    wire::{dot, eq, eq_at, num, scale, Wire},
    Result,
};
use jolt_field::{Field, One, Zero};
use qwen3_akita::{Query, E};
pub struct Column {
    pub query: Query,
    alpha: Vec<E>,
    pub active: bool,
    unit: E,
    factor: E,
    claim: E,
}
fn corner(x: &[E]) -> E {
    x.iter().copied().fold(E::one(), |x, y| x * y)
}
fn index(x: &[E]) -> E {
    x.iter().rev().fold(E::zero(), |v, &b| v + v + b)
}
fn labels(r: &Registration, z: E, x: &[E]) -> [E; DB] {
    // F5504–F5505. No table of size K*K or shifted copy.
    let lo = eq(&x[..9]);
    let hi = eq(&x[9..]);
    let scan = |v: &[E]| {
        let mut s = Vec::with_capacity(K + 1);
        s.push(E::zero());
        for &a in v {
            s.push(*s.last().unwrap() + a);
        }
        s
    };
    let a = scan(&lo);
    let b = scan(&hi);
    let prefix = |i: usize| {
        let (q, r) = (i / K, i % K);
        if r == 0 {
            b[q]
        } else {
            b[q] + hi[q] * a[r]
        }
    };
    let mut out = [E::zero(); DB];
    let mut now = E::zero();
    let mut next = prefix(1);
    out[0] = scale(next, 4097);
    for &(end, v) in &r.mass {
        let left = prefix(end);
        let right = prefix((end + 1).min(GAP));
        out[0] += scale(z * (left - now) + (right - next), v);
        now = left;
        next = right;
    }
    let mut i = GAP;
    let mut run = r
        .runs
        .partition_point(|&(start, _)| start <= -(BELOW as i64))
        - 1;
    while i < CORE {
        let g = i as i64 - (GAP + BELOW) as i64;
        let (v, limit) = if g > 1 << 22 {
            let v = (g + 512) >> 10;
            (v, 1024 * v + 512)
        } else {
            while run + 1 < r.runs.len() && r.runs[run + 1].0 <= g {
                run += 1
            }
            (
                r.runs[run].1,
                r.runs.get(run + 1).map_or((1 << 22) + 1, |a| a.0),
            )
        };
        let j = (i + (limit - g) as usize)
            .min(CORE)
            .min((i / DICT + 1) * DICT);
        out[i / DICT] += scale(z * (prefix(j - i / DICT * DICT) - prefix(i % DICT)), v);
        i = j;
    }
    out
}
fn slices(f: &mut Linear, x: &[E], coeff: &[E; 30]) {
    let col = eq(&x[..9]);
    let rows = eq(&x[9..14]);
    let mut time = vec![E::zero(); T];
    for (block, &v) in time.as_chunks_mut::<32>().0.iter_mut().zip(coeff) {
        for (c, &w) in block.iter_mut().zip(&rows) {
            *c = w * v
        }
    }
    f.word(EXT, time, col)
}
impl Column {
    pub fn begin(io: &mut Wire, r: &Registration, z: E, total: E) -> Result<Self> {
        let eta = io.coin();
        let (point, goal) = io.reduce(total, 18, 2)?;
        let values = io.take(8 * DB)?;
        let mut alpha = vec![];
        for v in values.as_chunks::<8>().0 {
            let limb = |j: usize| {
                (0..4)
                    .rev()
                    .fold(E::zero(), |s, k| scale(s, BASE) + v[4 * j + k] + num(32768))
            };
            alpha.push(-limb(0usize) - mark() * limb(1usize));
        }
        let claim = -goal - dot(&labels(r, z, &point), &alpha);
        let theta = corner(&point);
        let active = !theta.is_zero();
        let unit = if active { theta } else { E::one() };
        Ok(Self {
            query: Query { point, values },
            alpha,
            active,
            unit,
            factor: eta * unit,
            claim,
        })
    }
    pub fn sites(&self, f: &mut Linear, x: &[E], g: E, w: E) -> Result<()> {
        let (q, h) = x.split_at(18);
        let mask = eq(h);
        let tags = &mask[91..91 + DB];
        let center = (GAP + BELOW) as i64;
        let mut key = tags[0] * (E::one() - q[17]) * (mark() + num(center));
        let index18 = index(q);
        for (i, &v) in tags[..31].iter().enumerate() {
            key += v * (index18 + num((i * DICT) as i64 - center));
        }
        let last = tags[31];
        let fixed = q[15..].iter().fold(last, |z, &d| z * (E::one() - d));
        key += fixed * (index(&q[..15]) + num((31 * DICT) as i64 - center));
        let weight = dot(tags, &self.alpha) * eq_at(q, &self.query.point);
        f.goal -= g * key + w * weight * self.unit.inverse().ok_or("column unit")?;
        let mut co = [E::zero(); 30];
        let upper = eq(&q[14..]);
        for j in 0..13 {
            let v = g * last * upper[j + 2];
            f.goal += scale(v, BELOW as i64 + 1);
            co[j] = -v;
            co[13 + j] = scale(-v, BASE);
        }
        let v = g * last * upper[15];
        f.goal -= scale(v, 4100 * 1024 - 512);
        co[26] = scale(v, 1024);
        co[27] = scale(co[26], BASE);
        co[28] = v;
        slices(f, q, &co);
        Ok(())
    }
    pub fn finish(&self, f: &mut Linear, z: E, kernel: E, rho: E) {
        f.goal += rho * (self.claim - self.factor * kernel);
        let x = &self.query.point;
        let v = rho * self.alpha[31] * corner(&x[14..]) * z;
        f.goal -= scale(v, 4100);
        let mut co = [E::zero(); 30];
        co[26] = v;
        co[27] = scale(v, BASE);
        slices(f, x, &co)
    }
}
