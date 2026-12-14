//! Integer Qwen3 attention, one real 1024 x 128 head.
//! The verifier receives only Q,K,V, the registered exponential table,
//! a projected output claim and a proof. The reference A is prover-only.
include!("shared.inc");
use akita_pcs::custom_source::SignedBlockPoly;
use rayon::prelude::*;
use std::io::{Cursor, Read};
use std::time::Instant;

const TAG: &[u8] = b"atlas/qwen3-q10/attention/projected-1024x128/logup/v1";
const T: usize = 1024;
const D: usize = 128;
const N: usize = T * D;
const B: usize = 65536;
const H: i64 = 32768;
const VARS: usize = 17;
const LEVELS: usize = VARS + 5;
const FUTURE: i64 = 63 << 20;
const MATRICES: usize = 11;
const DIGITS: usize = 4;
const NC: usize = MATRICES + DIGITS;
const A: usize = 8;
const L: usize = 9;
const M: usize = 10;
type Blocks = Signed<16>;
const PIN: &str = "9e151e68cc1120609f695935424224627dd13db768ceddbcf4ae746fd52c874d";
fn el(x: i64) -> E {
    ext(scalar(x))
}
fn raw(x: E) -> [u8; 16] {
    let [a, b] = x.coeffs.map(|f| f.to_canonical_u64().to_le_bytes());
    let mut v = [0; 16];
    v[..8].copy_from_slice(&a);
    v[8..].copy_from_slice(&b);
    v
}
fn limb(k: usize) -> E {
    let w = scalar(1 << (32 * (k % 2)));
    if k < 2 {
        ext(w)
    } else {
        E::new(F::zero(), w)
    }
}
fn scale(i: usize) -> i64 {
    if i < B {
        1
    } else {
        65536
    }
}
fn cell(x: usize) -> Result<i16> {
    if x >= B {
        return Err("chosen 16-bit interval is too small".into());
    }
    Ok((x as i64 - H) as i16)
}
fn code(x: i16) -> usize {
    (i64::from(x) + H) as usize
}
fn content_hash(cat: &[u8]) -> String {
    digest(&[TAG, cat]).iter().map(|b| format!("{b:02x}")).collect()
}
fn write_frames(path: &str, frames: &[&[u8]]) -> Result<()> {
    let mut wire = Vec::new();
    for v in frames {
        wire.extend_from_slice(&(v.len() as u32).to_le_bytes());
        wire.extend_from_slice(v);
    }
    fs::write(path, wire)?;
    Ok(())
}
fn read_frames<const K: usize>(path: &str) -> Result<[Vec<u8>; K]> {
    if fs::metadata(path)?.len() > 1 << 23 {
        return Err("oversized proof".into());
    }
    let mut input = Cursor::new(fs::read(path)?);
    let mut frames: [Vec<u8>; K] = std::array::from_fn(|_| Vec::new());
    for v in &mut frames {
        let mut len = [0; 4];
        input.read_exact(&mut len)?;
        let n = u32::from_le_bytes(len) as usize;
        if n > 1 << 22 {
            return Err("oversized frame".into());
        }
        v.resize(n, 0);
        input.read_exact(v)?;
    }
    if input.position() != input.get_ref().len() as u64 {
        return Err("trailing proof".into());
    }
    Ok(frames)
}
struct Public {
    q: Vec<i32>,
    k: Vec<i32>,
    v: Vec<i32>,
    table: Vec<u8>,
    id: [u8; 32],
}
fn matrix(bytes: &[u8]) -> Result<Vec<i32>> {
    if bytes.len() != 4 * N {
        return Err("matrix size".into());
    }
    let a = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| i32::from_le_bytes(*w))
        .collect::<Vec<_>>();
    if a.iter().any(|x| !(-(1 << 23)..1 << 23).contains(x)) {
        return Err("24-bit input".into());
    }
    Ok(a)
}
impl Public {
    fn read() -> Result<Self> {
        let v = fs::read("input")?;
        if v.len() != 64 + 12 * N || v[0] != 127 || v[63] != 0 || v[..64].iter().any(|&x| x > 127) {
            return Err("table or input length".into());
        }
        let id = digest(&[TAG, PIN.as_bytes(), &v]);
        let table = v[..64].to_vec();
        let mut parts = v[64..].chunks_exact(4 * N);
        Ok(Self {
            q: matrix(parts.next().unwrap())?,
            k: matrix(parts.next().unwrap())?,
            v: matrix(parts.next().unwrap())?,
            id,
            table,
        })
    }
    fn exp(&self, x: usize) -> i64 {
        i64::from(self.table[(x >> 4).min(63)])
    }
    fn score(&self, t: usize, j: usize) -> i64 {
        self.q[t * D..][..D]
            .iter()
            .zip(&self.k[j * D..][..D])
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum()
    }
}
struct Fixed {
    peak: Vec<i64>,
    z: Vec<i64>,
    high: Vec<(usize, i64)>,
}
impl Fixed {
    fn parse(p: &Public, s: &[u8]) -> Result<Self> {
        if s.len() < T * 6 || s.len() > 6 * (T + N) || !s.len().is_multiple_of(6) {
            return Err("side information".into());
        }
        let mut peak = vec![];
        let mut z = vec![];
        let mut high = vec![];
        for (t, r) in s.chunks_exact(6).enumerate() {
            let a = u32::from_le_bytes(r[..4].try_into()?) as usize;
            let b = i16::from_le_bytes(r[4..].try_into()?);
            if t < T {
                if b < 0 || b as usize > t || !(127..=127 * (t + 1)).contains(&a) {
                    return Err("peak or denominator".into());
                }
                peak.push(p.score(t, b as usize));
                z.push(a as i64)
            } else {
                if a >= N || b == 0 || b.unsigned_abs() > 127 || high.last().is_some_and(|&(prev, _)| prev >= a)
                {
                    return Err("noncanonical output tail".into());
                }
                high.push((a, i64::from(b) * 65536));
            }
        }
        Ok(Self { peak, z, high })
    }
    fn correction(&self, eq: &[E], z: bool) -> E {
        // The committed low value is interpreted as its unsigned range-code.
        let mut out = if z {
            -el(H) * dot_base(&self.z, &eq[D..])
        } else {
            -el(H)
        };
        for &(i, h) in &self.high {
            out += el(h * if z { self.z[i / D] } else { 1 }) * eq[i % D] * eq[D + i / D];
        }
        out
    }
}
fn dot_base(a: &[i64], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(E::zero(), |acc, (&x, &y)| acc + el(x) * y)
}
fn gen(p: &Public, output: &[i32], fault: &str) -> Result<(Vec<u8>, Vec<Vec<i16>>, Vec<u16>)> {
    let mut fixed = vec![];
    let mut high = vec![];
    let mut columns = vec![vec![0i16; N]; MATRICES];
    let mut rem = vec![0u16; T * T];
    let mut counts = vec![0usize; B];
    for t in 0..T {
        let mut scores = (0..=t).map(|s| p.score(t, s)).collect::<Vec<_>>();
        let mut j = scores.iter().enumerate().max_by_key(|a| a.1).unwrap().0;
        if t == T - 1 && fault == "maximum" {
            j = scores.iter().enumerate().min_by_key(|a| a.1).unwrap().0;
        }
        let m = scores[j];
        scores.resize(T, m - FUTURE);
        let mut z = 0i64;
        let mut n = [0i64; D];
        for (s, sc) in scores.into_iter().enumerate() {
            let mut gap = m - sc;
            if gap < 0 && fault == "maximum" {
                gap = 0;
            }
            if !(0..1i64 << 32).contains(&gap) {
                return Err("directed gap".into());
            }
            let mut u = (gap >> 16) as usize;
            if fault == "quotient" && t == 20 && s == 0 {
                u ^= 1
            }
            let r = (gap & 65535) as usize;
            counts[u] += 1;
            counts[r] += 1;
            rem[t * T + s] = r as u16;
            columns[s / D][t * D + s % D] = cell(u)?;
            let w = p.exp(u);
            z += w;
            if w != 0 {
                for (o, &v) in n.iter_mut().zip(&p.v[s * D..][..D]) {
                    *o += w * i64::from(v)
                }
            }
        }
        if fault == "denominator" && t == T - 1 {
            z += 1
        }
        fixed.extend_from_slice(&(z as u32).to_le_bytes());
        fixed.extend_from_slice(&(j as i16).to_le_bytes());
        for (c, &num) in n.iter().enumerate() {
            let idx = t * D + c;
            let true_value = (2 * num + z).div_euclid(2 * z);
            if fault.is_empty() && i64::from(output[idx]) != true_value {
                return Err("inconsistent reference output".into());
            }
            let mut value = true_value;
            let mut h = 2 * num + z - 2 * z * value;
            if t == T - 1 && c == 2 {
                if fault == "output" {
                    value += 1
                }
                if fault == "slack" {
                    h += 1
                }
                if fault == "underflow" {
                    h = 2 * z + 2
                }
            }
            let low = value as i16;
            let top = (value - i64::from(low)) >> 16;
            if top != 0 {
                high.extend_from_slice(&(idx as u32).to_le_bytes());
                high.extend_from_slice(&(top as i16).to_le_bytes());
            }
            columns[A][idx] = low;
            columns[L][idx] = cell(h as usize)?;
            counts[code(low)] += 1;
            counts[h as usize] += 1;
            let j = (2 * z - 1 - h).max(0) as usize;
            if j >= B {
                return Err("upper slack outside 16-bit plan".into());
            }
            counts[j] += 1;
        }
    }
    fixed.extend(high);
    for (i, &n) in counts.iter().enumerate() {
        columns[M][i] = cell(n % B)?;
        columns[M][B + i] = cell(n / B)?;
    }
    if fault == "count" {
        columns[M][31] ^= 1
    }
    Ok((fixed, columns, rem))
}

struct Points {
    x: Vec<E>,
    y: Vec<E>,
    d: Vec<E>,
    eta: E,
    v: Vec<E>,
    out: Vec<E>,
}
impl Points {
    fn new(p: &Public, ch: &mut impl ProofChannel, side: &[u8], first: &[u8]) -> Result<Self> {
        public_bytes(ch, site(0, 0), &digest(&[&p.id, side, first]))?;
        let draws = ext_challenges::<E, _>(ch, site(0, 1), 45)?;
        let x = sc::equality(&draws[..7]);
        let y = sc::equality(&draws[7..17]);
        let d = sc::equality(&draws[17..27]);
        let eta = draws[27];
        let out = draws[28..].to_vec();
        let v =
            p.v.chunks_exact(D)
                .map(|a| {
                    a.iter()
                        .zip(&x)
                        .fold(E::zero(), |acc, (&v, &c)| acc + el(i64::from(v)) * c)
                })
                .collect();
        Ok(Self { x, y, d, eta, v, out })
    }
    fn weight(&self, t: usize, s: usize) -> E {
        (self.y[t] + self.y[t]) * self.v[s] + self.eta * self.d[t]
    }
    fn histogram(&self, cols: &[Vec<i16>], fault: &str) -> Result<Vec<Vec<i16>>> {
        let mut hist = vec![E::zero(); B];
        for t in 0..T {
            for s in 0..T {
                let index = code(cols[s / D][t * D + s % D]);
                hist[index] += self.weight(t, s)
            }
        }
        if fault == "hist" {
            hist[0] += E::one()
        }
        let mut extra = vec![vec![0; N]; DIGITS];
        for (i, value) in hist.iter().enumerate() {
            for (j, c) in value.coeffs.iter().enumerate() {
                let n = c.to_canonical_u64();
                for h in 0..2 {
                    for k in 0..2 {
                        extra[j * 2 + k][i + h * B] = cell(((n >> (32 * k + 16 * h)) & 65535) as usize)?;
                    }
                }
            }
        }
        Ok(extra)
    }
    fn point_value(&self, a: &[i32]) -> E {
        a.iter()
            .zip(sc::equality(&self.out))
            .fold(E::zero(), |acc, (&x, c)| acc + el(i64::from(x)) * c)
    }
}

// A level of the fractional sum is a table of (numerator, denominator).
#[derive(Clone, Copy, Debug)]
struct Frac(E, E);
impl Frac {
    fn merge(self, b: Self) -> Self {
        Self(self.0 * b.1 + self.1 * b.0, self.1 * b.1)
    }
    fn line(self, b: Self, r: E) -> Self {
        Self(self.0 + r * (b.0 - self.0), self.1 + r * (b.1 - self.1))
    }
    fn mix(self, r: E) -> E {
        self.0 + r * self.1
    }
}
fn leaves(f: &Fixed, pt: &Points, cols: &[Vec<i16>], r: &[u16], z: E, mu: E) -> Vec<Frac> {
    let mut a = vec![Frac(E::zero(), E::one()); N * 32];
    a.par_chunks_exact_mut(N)
        .take(20)
        .enumerate()
        .for_each(|(j, lane)| {
            for (i, out) in lane.iter_mut().enumerate() {
                let (t, col) = (i / D, i % D);
                let val = |k: usize| el(i64::from(cols[k][i]) + H);
                *out = match j {
                    0..=7 => Frac(E::one() + mu * pt.weight(t, j * D + col), z - val(j)),
                    8..=15 => Frac(E::one(), z - el(i64::from(r[t * T + (j - 8) * D + col]))),
                    16 => Frac(E::one(), z - val(A)),
                    17 => Frac(E::one(), z - val(L)),
                    18 => Frac(E::one(), z - el(2 * f.z[t] - 1) + val(L)),
                    19 => {
                        let ext_value = (0..DIGITS).fold(E::zero(), |acc, k| acc + limb(k) * val(MATRICES + k));
                        Frac(-el(scale(i)) * (val(M) + mu * ext_value), z - el((i % B) as i64))
                    }
                    _ => unreachable!(),
                }
            }
        });
    a
}
fn gkr(ch: &mut impl ProofChannel, leaf: Option<Vec<Frac>>) -> Result<(Vec<E>, Frac)> {
    let prover = leaf.is_some();
    let mut levels = Vec::new();
    let mut root = [E::zero()];
    if let Some(mut a) = leaf {
        if a.len() != 1 << LEVELS {
            return Err("bad tree size".into());
        }
        while a.len() > 1 {
            let v = a.par_chunks_exact(2).map(|w| w[0].merge(w[1])).collect();
            levels.push(a);
            a = v;
        }
        if a[0].0 != E::zero() {
            return Err("nonzero logarithmic sum".into());
        }
        root[0] = a[0].1;
    }
    exchange_extension_group::<F, E, _>(ch, site(2, 0), &mut root)?;
    if root[0] == E::zero() {
        return Err("zero denominator".into());
    }
    let mut claim = Frac(E::zero(), root[0]);
    let mut x: Vec<E> = vec![];
    for depth in 0..LEVELS {
        let stage = 3 + depth as u32;
        let rho = ext_challenge(ch, site(stage, 0))?;
        let mut sum = claim.mix(rho);
        let mut v = levels.pop().unwrap_or_default();
        let mut eq = if prover { sc::equality(&x) } else { vec![] };
        let mut y = Vec::new();
        for round in 0..depth {
            let mut msg = [E::zero(); 3];
            if prover {
                msg = v
                    .par_chunks_exact(4)
                    .zip(eq.par_chunks_exact(2))
                    .fold(
                        || [E::zero(); 3],
                        |mut a, (s, b)| {
                            let (mut l, mut r, mut e) = (s[0], s[1], b[0]);
                            let delta = |l: Frac, r: Frac| Frac(r.0 - l.0, r.1 - l.1);
                            let (dl, dr, de) = (delta(l, s[2]), delta(r, s[3]), b[1] - b[0]);
                            for u in 0..=3 {
                                if u != 1 {
                                    a[if u == 0 { 0 } else { u - 1 }] += e * l.merge(r).mix(rho);
                                }
                                l = Frac(l.0 + dl.0, l.1 + dl.1);
                                r = Frac(r.0 + dr.0, r.1 + dr.1);
                                e += de;
                            }
                            a
                        },
                    )
                    .reduce(|| [E::zero(); 3], |a, b| std::array::from_fn(|t| a[t] + b[t]))
            }
            let a = sc::round(ch, stage, round + 1, &mut msg, &mut sum)?;
            if prover {
                let n = v.len() / 2;
                for i in 0..n / 2 {
                    v[2 * i] = v[4 * i].line(v[4 * i + 2], a);
                    v[2 * i + 1] = v[4 * i + 1].line(v[4 * i + 3], a);
                }
                v.truncate(n);
                fold(&mut eq, a);
            }
            y.push(a)
        }
        let mut pair = if prover {
            [v[0].0, v[0].1, v[1].0, v[1].1]
        } else {
            [E::zero(); 4]
        };
        exchange_extension_group::<F, E, _>(ch, site(stage, depth + 1), &mut pair)?;
        let left = Frac(pair[0], pair[1]);
        let right = Frac(pair[2], pair[3]);
        if sum != sc::product_point(&x, &y) * left.merge(right).mix(rho) {
            return Err("fraction tree terminal".into());
        }
        let a = ext_challenge(ch, site(stage, depth + 2))?;
        claim = left.line(right, a);
        y.insert(0, a);
        x = y;
    }
    Ok((x, claim))
}

// Only the prover constructs the six dense columns of coefficients. At the
// terminal point the verifier evaluates each by a product or a short sum.
struct Linear {
    factors: [[E; 6]; NC],
    target: E,
    p: Vec<E>,
}
fn causal(p: &Public, f: &Fixed, x: &[E], y: &[E], lambda: &[E]) -> E {
    // The eight weighted slices together give just one prefix vector.
    let mut acc = [E::zero(); D];
    let total = lambda.iter().copied().fold(E::zero(), |a, b| a + b);
    let mut prefix = E::zero();
    let mut result = E::zero();
    for t in 0..T {
        let w = x[t % D] * lambda[t / D];
        prefix += w;
        let mut v = E::zero();
        for (j, a) in acc.iter_mut().enumerate() {
            *a += el(i64::from(p.k[t * D + j])) * w;
            v += el(i64::from(p.q[t * D + j])) * *a;
        }
        result += y[t] * (prefix * el(f.peak[t]) - v + (total - prefix) * el(FUTURE))
    }
    result
}
impl Linear {
    fn new(p: &Public, f: &Fixed, pt: &Points, leaf: &[E], r: Frac, z: E, mu: E, tag: &[E], output: E) -> Self {
        let x = sc::equality(&leaf[..7]);
        let y = sc::equality(&leaf[7..VARS]);
        let lambda = sc::equality(&leaf[VARS..]);
        let yu = dot(&y, &pt.y);
        let yd = dot(&y, &pt.d);
        let mut n = E::zero();
        let mut den = E::zero();
        for lane in 0..8 {
            n += lambda[lane] * (E::one() + mu * ((yu + yu) * dot(&x, &pt.v[lane * D..][..D]) + pt.eta * yd));
            den += lambda[lane] * z
        }
        let key = leaf[..16]
            .iter()
            .enumerate()
            .fold(E::zero(), |a, (i, &u)| a + el(1 << i) * u);
        for (i, &w) in lambda.iter().enumerate().skip(8) {
            if i < 19 {
                n += w;
            }
            den += w * match i {
                8..=17 => z,
                18 => z - el(2) * dot_base(&f.z, &y) + E::one(),
                19 => z - key,
                _ => E::one(),
            };
        }
        den -= causal(p, f, &x, &y, &lambda[8..16]);
        let mut factors = [[E::zero(); 6]; NC];
        for j in 0..8 {
            factors[j][0] = (el(65536) * lambda[8 + j] - lambda[j]) * tag[0];
        }
        factors[A][0] = -lambda[16] * tag[0];
        factors[L][0] = (lambda[18] - lambda[17]) * tag[0];
        factors[M][1] = lambda[19] * tag[1];
        for k in 0..DIGITS {
            factors[MATRICES + k][1] = lambda[19] * tag[1] * mu * limb(k);
            factors[MATRICES + k][4] = -tag[2] * limb(k);
        }
        factors[L][2] = tag[2];
        factors[A][3] = tag[2] + tag[2];
        factors[A][5] = tag[3];
        let zx = dot_base(&f.z, &pt.y) - pt.eta * dot_base(&f.z, &pt.d);
        let fix = f.correction(&[&pt.x[..], &pt.y[..]].concat(), true);
        let offset = f.correction(
            &[sc::equality(&pt.out[..7]), sc::equality(&pt.out[7..])].concat(),
            false,
        );
        Self {
            factors,
            target: tag[0] * (r.1 - den)
                + tag[1] * (n - r.0)
                + tag[2] * (zx - el(2) * fix)
                + tag[3] * (output - offset),
            p: leaf[..VARS].to_vec(),
        }
    }
    fn eval(&self, p: &Public, f: &Fixed, pt: &Points, u: &[E]) -> [E; 6] {
        // For scale = 1 or 65536 the multilinearization of eq * scale
        // changes only the top bit. Do not multiply off-cube extensions.
        let e = sc::product_point(&self.p, u);
        let low = sc::product_point(&self.p[..16], &u[..16]);
        let axis = |a: E, b: E| (E::one() - a) * (E::one() - b) + el(65536) * a * b;
        let scaled = low * axis(self.p[16], u[16]);
        let row = sc::equality(&u[7..]);
        let col = dot(&pt.x, &sc::equality(&u[..7]));
        let biased = col * (0..T).fold(E::zero(), |s, t| s + el(f.z[t]) * pt.y[t] * row[t]);
        let pow = |x: E| E::one() + el(65535) * x;
        let exp = pow(u[16])
            * u[10..16].iter().fold(E::one(), |a, &r| a * (E::one() - r))
            * sc::equality(&u[4..10])
                .iter()
                .enumerate()
                .fold(E::zero(), |a, (i, w)| a + el(p.exp(16 * i)) * *w);
        [
            e,
            scaled,
            col * dot(&row, &pt.y),
            biased,
            exp,
            sc::product_point(&pt.out, u),
        ]
    }
    fn sides(&self, p: &Public, f: &Fixed, pt: &Points, cols: &[Vec<i16>]) -> Vec<(Vec<E>, Vec<E>)> {
        let g = sc::equality(&self.p);
        let h = sc::equality(&pt.out);
        // Aggregate columns first, so that only six dot products are folded.
        (0..6usize)
            .into_par_iter()
            .map(|j| {
                let basis = (0..N)
                    .map(|i| match j {
                        0 => g[i],
                        1 => g[i] * el(scale(i)),
                        2 => pt.x[i % D] * pt.y[i / D],
                        3 => pt.x[i % D] * pt.y[i / D] * el(f.z[i / D]),
                        4 => el(p.exp(i % B) * scale(i)),
                        _ => h[i],
                    })
                    .collect::<Vec<_>>();
                let mut values = vec![E::zero(); N];
                for i in 0..NC {
                    let weight = self.factors[i][j];
                    if weight != E::zero() {
                        for (dst, &v) in values.iter_mut().zip(&cols[i]) {
                            *dst += weight * el(i64::from(v) + H)
                        }
                    }
                }
                (basis, values)
            })
            .collect()
    }
    fn run(
        &self,
        ch: &mut impl ProofChannel,
        p: &Public,
        f: &Fixed,
        pt: &Points,
        cols: Option<&[Vec<i16>]>,
    ) -> Result<(Vec<E>, Vec<E>)> {
        let mut sides = cols.map(|a| self.sides(p, f, pt, a)).unwrap_or_default();
        let mut point = vec![];
        let mut sum = self.target;
        for i in 0..VARS {
            let mut msg = [E::zero(); 2];
            for (x, y) in &sides {
                for k in 0..x.len() / 2 {
                    let t = 2 * k;
                    msg[0] += x[t] * y[t];
                    msg[1] += (x[t + 1] + x[t + 1] - x[t]) * (y[t + 1] + y[t + 1] - y[t]);
                }
            }
            let u = sc::round(ch, 40, i, &mut msg, &mut sum)?;
            for (x, y) in &mut sides {
                fold(x, u);
                fold(y, u)
            }
            point.push(u)
        }
        let mut v = vec![E::zero(); NC];
        if let Some(cols) = cols {
            let w = sc::equality(&point);
            v.par_iter_mut().zip(cols).for_each(|(u, a)| {
                *u = a
                    .iter()
                    .zip(&w)
                    .fold(E::zero(), |v, (&k, &t)| v + el(i64::from(k)) * t);
            });
        }
        exchange_extension_group::<F, E, _>(ch, site(41, 0), &mut v)?;
        let weights = self.eval(p, f, pt, &point);
        for (col, &val) in self.factors.iter().zip(&v) {
            sum -= dot(col, &weights) * (val + el(H));
        }
        if sum != E::zero() {
            return Err("terminal attention equation".into());
        }
        Ok((point, v))
    }
}

fn reduce(
    ch: &mut impl ProofChannel,
    p: &Public,
    f: &Fixed,
    pt: &Points,
    second: &[u8],
    value: E,
    data: Option<(&[Vec<i16>], &[u16])>,
) -> Result<(Vec<E>, Vec<E>)> {
    public_bytes(ch, site(1, 0), &digest(&[second, &raw(value)]))?;
    let z = ext_challenge(ch, site(1, 1))?;
    let mu = ext_challenge(ch, site(1, 2))?;
    let leaf = data.map(|(a, b)| leaves(f, pt, a, b, z, mu));
    let (v, r) = gkr(ch, leaf)?;
    let tag = ext_challenges::<E, _>(ch, site(39, 0), 4)?;
    Linear::new(p, f, pt, &v, r, z, mu, &tag, value).run(ch, p, f, pt, data.map(|(a, _)| a))
}

fn read_value(s: &[u8]) -> Result<E> {
    if s.len() != 16 {
        return Err("expected a single field element".into());
    }
    let value = E::new(
        F::from_u64(u64::from_le_bytes(s[..8].try_into()?)),
        F::from_u64(u64::from_le_bytes(s[8..].try_into()?)),
    );
    if raw(value) != s {
        return Err("noncanonical projected value".into());
    }
    Ok(value)
}
fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    let action = args.get(1).ok_or("action")?.as_str();
    if action == "plan" {
        let p = catalog::<Blocks>(vec![], "base.akita", VARS)?;
        let prev = PrecommittedProducer::try_new(p, Blocks::committed_source_contract()?)?;
        catalog::<Blocks>(vec![prev], "joint.akita", VARS)?;
        println!("{}", content_hash(&fs::read("joint.akita")?));
        return Ok(());
    }
    let cat = fs::read("joint.akita")?;
    if content_hash(&cat) != PIN {
        return Err("catalog pin".into());
    }
    let p = Public::read()?;
    let scheme = AkitaCommitmentScheme::<Blocks>::new(TrustedScheduleCatalog::<Blocks>::from_artifact_bytes(
        &cat, CHUNKS,
    )?);
    let row = scheme.schedules().rows().next().ok_or("schedule")?;
    let mp = &row.profiles().precommitteds[0];
    let dp = &row.profiles().final_group;
    let setup = scheme.setup_prover(VARS, NC)?;
    if action == "verify" {
        let [side, first, second, claim, red, proof] = read_frames("packet")?;
        let value = read_value(&claim)?;
        let f = Fixed::parse(&p, &side)?;
        let mut ch = new_verifier_channel(TAG, &red);
        let pt = Points::new(&p, &mut ch, &side, &first)?;
        let (u, v) = reduce(&mut ch, &p, &f, &pt, &second, value, None)?;
        ch.check_eof()?;
        let wg = parse(*mp, &first)?;
        let dg = parse(*dp, &second)?;
        let claims = vec![
            PolynomialGroupClaims::new(u.clone(), v[..MATRICES].to_vec(), &wg)?,
            PolynomialGroupClaims::new(u, v[MATRICES..].to_vec(), &dg)?,
        ];
        let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
        let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
        let bind = digest(&[TAG, &p.id, &side, &first, &second, &claim, &red]);
        verifier.batched_verify(&proof, &bind, st, BasisMode::Lagrange, SetupPolicy::Check(None))?;
        println!(
            "verified projection point {:?} value {:?}",
            digest(&[&pt.out.iter().flat_map(|v| raw(*v)).collect::<Vec<_>>()]),
            raw(value)
        );
        return Ok(());
    }
    if action != "prove" {
        return Err("expected prove or verify".into());
    }
    let fault = args.get(2).map(|s| s.as_str()).unwrap_or("");
    let base = TrustedScheduleCatalog::<Blocks>::from_artifact_bytes(&fs::read("base.akita")?, CHUNKS)?;
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let output = matrix(&fs::read("reference")?)?;
    let start = Instant::now();
    let (side, mut cols, remainder) = gen(&p, &output, fault)?;
    let f = Fixed::parse(&p, &side)?;
    let trace = start.elapsed();
    let polys = |v: &[Vec<i16>]| {
        v.iter()
            .map(|x| SignedBlockPoly::i16(x.clone(), VARS))
            .collect::<std::result::Result<Vec<_>, _>>()
    };
    let a = backend.commit(
        &base,
        &backend.import_source(polys(&cols)?)?,
        GroupContext::explicit(mp),
    )?;
    let first = coeff(&a.committed_group);
    let mut ch = new_prover_channel(TAG);
    let pt = Points::new(&p, &mut ch, &side, &first)?;
    let mut value = pt.point_value(&output);
    if fault == "evaluation" {
        value += E::one();
    }
    let claim = raw(value);
    let extra = pt.histogram(&cols, fault)?;
    let b = backend.commit(
        scheme.schedules(),
        &backend.import_source(polys(&extra)?)?,
        GroupContext::explicit(dp),
    )?;
    let second = coeff(&b.committed_group);
    cols.extend(extra);
    let prepared = start.elapsed();
    let (u, v) = reduce(&mut ch, &p, &f, &pt, &second, value, Some((&cols, &remainder)))?;
    let red = ch.narg_string().to_vec();
    let reduced = start.elapsed();
    let claims = vec![
        PolynomialGroupClaims::new(u.clone(), v[..MATRICES].to_vec(), a.committed_group)?,
        PolynomialGroupClaims::new(u, v[MATRICES..].to_vec(), b.committed_group)?,
    ];
    let open = SelectedProverOpeningData::from_committed_claims::<Blocks>(
        OpeningClaims::from_groups(claims)?,
        vec![a.private_handle, b.private_handle],
        scheme.schedules(),
    )?;
    let bind = digest(&[TAG, &p.id, &side, &first, &second, &claim, &red]);
    let proof = scheme.batched_prove(&setup, open, &backend, &bind, BasisMode::Lagrange)?;
    let done = start.elapsed();
    write_frames("packet", &[&side, &first, &second, &claim, &red, &proof])?;
    println!(
        "packet {} {} {} {} {} {} {}",
        side.len(),
        first.len(),
        second.len(),
        claim.len(),
        red.len(),
        proof.len(),
        fs::metadata("packet")?.len()
    );
    println!(
        "intervals {} {} {} {}",
        trace.as_nanos(),
        (prepared - trace).as_nanos(),
        (reduced - prepared).as_nanos(),
        (done - reduced).as_nanos()
    );
    Ok(())
}
