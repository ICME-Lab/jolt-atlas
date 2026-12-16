// Chronological input, physical signed columns and public side data.
const K: usize = 1024;
const S: usize = 57;
const B: i64 = 65536;
const UNKNOWN: usize = usize::MAX;
const CAP: i64 = (1 << 26) - 1;
const NOS: usize = 128;
const TAG: &[u8] = b"atlas/qwen3/complete-normalization/v1";
type Config = Signed<16>;
type Point = (Vec<E>, E);
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    t: usize,
    hp: usize,
    old: bool,
    direct: bool,
}
impl Shape {
    fn new(n: usize, hp: usize, mode: &str) -> Result<Self> {
        let (old, direct) = match mode {
            "legacy" => (true, true),
            "centered" => (true, false),
            "single" => (false, false),
            "fallback" => (false, true),
            _ => return Err("mode".into()),
        };
        if !(1..=1024).contains(&n) || !hp.is_power_of_two() || hp > 128 {
            return Err("shape".into());
        }
        Ok(Self {
            n,
            t: n.max(64).next_power_of_two(),
            hp,
            old,
            direct,
        })
    }
    fn arithmetic(self) -> &'static str {
        if self.old {
            "old"
        } else {
            "switch"
        }
    }
    fn lanes(self) -> usize {
        self.t.min(256)
    }
    fn blocks(self) -> usize {
        self.t / self.lanes()
    }
    fn bits(self) -> usize {
        self.t.ilog2() as usize
    }
    fn cols(self) -> usize {
        2 + usize::from(self.old)
    }
    fn labels(self) -> usize {
        if self.direct {
            4
        } else if self.old {
            2
        } else {
            1
        }
    }
    fn width(self) -> usize {
        self.cols() * S + self.hp
    }
    fn four_bytes(self) -> usize {
        S * self.n * K * 4
    }
}
#[derive(Clone, Copy, Default)]
struct Gain {
    g: i64,
    digits: [i8; 5],
}
impl Gain {
    fn new(g: i64) -> Result<Self> {
        if !(-196608..=196608).contains(&g) {
            return Err("gain".into());
        }
        let (mut a, mut b, mut n) = (g, 1, 0);
        let mut v = Self {
            g,
            ..Default::default()
        };
        while a != 0 {
            let digit = if a & 1 == 1 { 2 - (a & 3) } else { 0 };
            if digit != 0 {
                if b > 19 || n == 5 {
                    return Err("gain digits".into());
                }
                v.digits[n] = (digit * b) as i8;
                n += 1;
            }
            a = (a - digit) / 2;
            b += 1;
        }
        Ok(v)
    }
}
#[derive(Clone, Default)]
struct Row {
    energy: i64,
    q: i64,
    a: i64,
    digits: [i64; 19],
    bits: usize,
    offset: usize,
}
fn nearest(n: u128, d: u128) -> i64 {
    (((4 * n / d).isqrt() + 1) / 2) as i64
}
impl Row {
    fn new(en: i64, old: bool, offset: usize) -> Result<Self> {
        if !(0..=1 << 56).contains(&en) {
            return Err("row energy".into());
        }
        let d = 4 * en + 4295;
        let mut r = Self {
            energy: en,
            offset,
            ..Default::default()
        };
        if old {
            let h = d.isqrt();
            r.a = ((1 << 31) + h) / (2 * h);
            r.q = 1 << 24;
        } else if 25 * en <= (96 * B).pow(2) {
            r.q = B;
            for (i, v) in r.digits.iter_mut().enumerate() {
                *v = nearest(((64 * B as u128) << i).pow(2), d as u128);
            }
        } else {
            r.a = 1 + (((64 * B).pow(2) - 1) / d).isqrt();
            r.q = nearest((r.a as u128).pow(2) * d as u128, 4096);
            if !(B..=1 << 24).contains(&r.q) {
                return Err("divisor".into());
            }
            let top = (r.q - 1) / B;
            if top != 0 {
                r.bits = top.ilog2() as usize + 1
            }
        }
        Ok(r)
    }
    fn slope(&self, g: Gain) -> i64 {
        if self.a != 0 {
            return self.a * g.g;
        }
        let mut z = 0;
        for d in g.digits {
            if d == 0 {
                break;
            }
            let v = self.digits[d.unsigned_abs() as usize - 1];
            z += if d > 0 { v } else { -v };
        }
        z
    }
    fn displacement(&self, indices: &[u8], j: usize) -> Result<i64> {
        if self.bits == 0 {
            return Ok(0);
        }
        let pos = j * self.bits;
        let ptr = self.offset + pos / 8;
        let mut v = indices[ptr] as usize;
        if pos % 8 + self.bits > 8 {
            v |= (indices[ptr + 1] as usize) << 8
        }
        let v = ((v >> (pos % 8)) & ((1 << self.bits) - 1)) as i64;
        if v > (self.q - 1) / B {
            return Err("displacement index".into());
        }
        Ok((v * B).min(self.q - B))
    }
}
struct Input {
    c: Shape,
    gain: Vec<Gain>,
    high: Vec<usize>,
    id: [u8; 32],
}
fn bytes(path: &str, n: usize) -> Result<Vec<u8>> {
    if fs::metadata(path)?.len() != n as u64 {
        return Err("input length".into());
    }
    Ok(fs::read(path)?)
}
impl Input {
    fn new(c: Shape, base: &str, cat: &[u8]) -> Result<Self> {
        let g = bytes(&format!("{base}/gain"), 4 * S * K)?;
        let gain = g
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&u| Gain::new(i32::from_le_bytes(u) as i64))
            .collect::<Result<Vec<_>>>()?;
        let d = bytes(&format!("{base}/{}.dir", c.arithmetic()), 2 * S * K / 8)?;
        let mut occ = 0;
        let high = (0..2 * S * K)
            .map(|i| {
                if d[i / 8] >> (i % 8) & 1 == 0 {
                    return UNKNOWN;
                }
                occ += 1;
                occ - 1
            })
            .collect();
        if occ > c.hp * K || (c.hp > 1 && occ <= c.hp * K / 2) {
            return Err("directory width".into());
        }
        let id = digest(&[
            TAG,
            cat,
            &(c.n as u64).to_le_bytes(),
            c.arithmetic().as_bytes(),
            &g,
            &d,
        ]);
        Ok(Self { c, gain, high, id })
    }
    fn hi(&self, i: usize, k: usize) -> usize {
        self.high[(2 * (i / K) + k) * K + i % K]
    }
    fn flat(&self, i: usize, k: usize) -> usize {
        (self.c.cols() * (i / K) + k) * K + i % K
    }
    fn receipt(&self, commit: &[u8]) -> String {
        digest(&[TAG, &self.id, commit])
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}
fn add_i16(cols: &mut [Vec<i16>], c: Shape, loc: usize, t: usize, x: i16) {
    cols[loc / K][loc % K * c.t + t] = x;
}
fn signed(x: i64) -> (i16, i64) {
    (x as i16, (x + 32768) >> 16)
}
struct Witness {
    cols: Vec<Vec<i16>>,
    words: Vec<[u16; 2]>,
    extra: Vec<[u16; 2]>,
}
impl Witness {
    fn get(&self, p: &Input, i: usize, k: usize, t: usize) -> i64 {
        let g = p.flat(i, k);
        let mut v = self.cols[g / K][g % K * p.c.t + t] as i64;
        if k < 2 {
            let h = p.hi(i, k);
            if h != UNKNOWN {
                v += B * self.cols[p.c.cols() * S + h / K][h % K * p.c.t + t] as i64;
            }
        }
        v
    }
    fn build(p: &Input, x: &[u8]) -> Result<(Self, Vec<u8>)> {
        let c = p.c;
        let mut cols = vec![vec![0i16; K * c.t]; c.width()];
        let mut words = vec![[0u16; 2]; 64 * K * c.t * c.labels() / 2];
        let mut cnt = vec![0u32; 65536];
        cnt[0] = ((64 - S) * K * c.t * c.labels()) as u32;
        let mut side = Vec::new();
        let mut shifts = Vec::new();
        let mut parity = vec![0u8; c.lanes() / 8];
        let xx = x.as_chunks::<4>().0;
        for s in 0..S {
            for t in 0..c.t {
                let time = t ^ s;
                let mut xs = [0i64; K];
                if time < c.n {
                    for (j, v) in xs.iter_mut().enumerate() {
                        *v = i32::from_le_bytes(xx[(s * c.n + time) * K + j]) as i64;
                        if v.abs() >= 1 << 27 {
                            return Err("author input range".into());
                        }
                    }
                }
                let energy = xs.iter().map(|x| (*x as i128).pow(2)).sum::<i128>();
                let r = Row::new(energy.try_into()?, c.old, shifts.len())?;
                side.extend(r.energy.to_le_bytes());
                shifts.resize(r.offset + K * r.bits / 8, 0u8);
                for (j, &x) in xs.iter().enumerate() {
                    let i = s * K + j;
                    let m = x.checked_mul(r.slope(p.gain[i])).ok_or("numerator")?;
                    let div = m + r.q / 2;
                    let (y, rem) = (div.div_euclid(r.q), div.rem_euclid(r.q));
                    let a = (rem >> 8) - 32768;
                    if c.old {
                        add_i16(&mut cols, c, p.flat(i, 2), t, a as i16)
                    }
                    for (k, v) in [x, y].into_iter().enumerate() {
                        let (lo, hi) = signed(v);
                        if hi.abs() > 127 {
                            return Err("author high cap".into());
                        }
                        add_i16(&mut cols, c, p.flat(i, k), t, lo);
                        let h = p.hi(i, k);
                        if h != UNKNOWN {
                            add_i16(&mut cols, c, c.cols() * S * K + h, t, hi as i16)
                        } else if hi != 0 {
                            return Err("missing high".into());
                        }
                    }
                    let lane = t % c.lanes();
                    parity[lane / 8] ^= (((x ^ y) & 1) as u8) << (lane % 8);
                    let mut labels = [0u16; 4];
                    if c.old {
                        labels[0] = (a + 32768) as u16;
                        labels[1] = ((rem & 255) << 8) as u16;
                    } else {
                        let code = rem / B;
                        let off = (code * B).min(r.q - B);
                        labels[0] = (rem - off).try_into()?;
                        for b in 0..r.bits {
                            let pos = j * r.bits + b;
                            shifts[r.offset + pos / 8] |= (((code >> b) & 1) as u8) << (pos % 8)
                        }
                    }
                    if c.direct {
                        labels[2] = (x + 32768) as u16;
                        labels[3] = (y + 32768) as u16;
                    }
                    let base = (i * c.t + t) * c.labels();
                    for (z, &v) in labels.iter().take(c.labels()).enumerate() {
                        words[(base + z) / 2][(base + z) % 2] = v;
                        cnt[v as usize] += 1;
                    }
                }
            }
        }
        side.extend(shifts);
        for count in cnt {
            side.extend(count.to_le_bytes())
        }
        let mut extra = Vec::new();
        if c.direct {
            let mut high = [0u32; 256];
            for poly in &cols[c.cols() * S..] {
                for pair in poly.as_chunks::<2>().0 {
                    extra.push(pair.map(|x| {
                        let v = (x + 128) as u16;
                        high[v as usize] += 1;
                        v
                    }));
                }
            }
            for count in high {
                side.extend(count.to_le_bytes())
            }
        } else {
            side.extend(parity)
        }
        Ok((Self { cols, words, extra }, side))
    }
}
struct Side<'a> {
    rows: Vec<Row>,
    indices: &'a [u8],
    counts: Vec<u32>,
    high: Vec<u32>,
    parity: &'a [u8],
}
fn histogram(data: &[u8], sum: usize) -> Result<Vec<u32>> {
    let v = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| u32::from_le_bytes(*x))
        .collect::<Vec<_>>();
    if v.iter().map(|&x| x as u64).sum::<u64>() != sum as u64 {
        return Err("histogram length".into());
    }
    Ok(v)
}
impl<'a> Side<'a> {
    fn new(c: Shape, v: &'a [u8]) -> Result<Self> {
        let mut rows = Vec::new();
        let mut off = 0;
        let start = 8 * S * c.t;
        if v.len() < start {
            return Err("energy payload".into());
        }
        for (i, word) in v[..start].as_chunks::<8>().0.iter().enumerate() {
            let r = Row::new(i64::from_le_bytes(*word), c.old, off)?;
            if ((i % c.t) ^ (i / c.t)) >= c.n && r.energy != 0 {
                return Err("padding energy".into());
            }
            off += r.bits * K / 8;
            rows.push(r);
        }
        let h = start + off;
        let a = h + 4 * 65536;
        if v.len() != a + if c.direct { 1024 } else { c.lanes() / 8 } {
            return Err("side length".into());
        }
        let counts = histogram(&v[h..a], 64 * K * c.labels() * c.t)?;
        let (high, parity) = if c.direct {
            let high = histogram(&v[a..], c.hp * K * c.t)?;
            if high[0] != 0 {
                return Err("high zero key".into());
            }
            (high, &v[..0])
        } else {
            (Vec::new(), &v[a..])
        };
        Ok(Self {
            rows,
            indices: &v[start..h],
            counts,
            high,
            parity,
        })
    }
}
