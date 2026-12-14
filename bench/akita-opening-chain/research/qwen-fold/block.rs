//! Final position of the first QWEN3S13 block. Only public, short vectors
//! and the attention scalar products use integer arithmetic at verification.
use super::*;
pub(super) const BLOCK_TAG: &[u8] = b"atlas/research/qwen3-s13/first-block/last-of-1024/tiled-v1";
pub(super) const WN: usize = 24;
const C: usize = 128;
const HEADS: usize = 16;
const DIMS: usize = K * K;
const AUX: usize = 145410;
#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub slots: usize,
    pub vars: usize,
    pub hint: usize,
    pub output: usize,
    pub sites: [(&'static str, usize); 7],
    v_end: usize,
    k_end: usize,
    q_end: usize,
}
impl Layout {
    pub(super) fn from_ids(ids: &[u8]) -> Result<Self> {
        let ids = ids.get(..4096).ok_or("short request")?;
        let slots = ids.as_chunks::<4>().0.iter().collect::<BTreeSet<_>>().len();
        let hint = 4096 + slots * K * 2 + AUX;
        let av = 4096 + slots * K * 2;
        let output = hint + av + 40960;
        let v_end = 10 * slots;
        let k_end = v_end + 4 * slots;
        let q_end = k_end + 8;
        let vars = (q_end * K).next_power_of_two().ilog2() as usize;
        let sites = [
            ("Q", 0),
            ("K", 4096),
            ("AV", av),
            ("O", av + 8192),
            ("gate", av + 12288),
            ("up", av + 24576),
            ("down", av + 36864),
        ];
        Ok(Self {
            slots,
            vars,
            hint,
            output,
            sites,
            v_end,
            k_end,
            q_end,
        })
    }
}
pub(super) fn read(layout: Layout) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for (file, n) in [
        ("ids", 4096),
        ("embeddings.i16", layout.slots * K * 2),
        ("constants", AUX),
        ("hints", layout.output - layout.hint),
        ("output.i32", K * 4),
    ] {
        let b = fs::read(file)?;
        if b.len() != n {
            return Err(format!("length of {file}").into());
        }
        bytes.extend(b);
    }
    Ok(bytes)
}
pub(super) fn take(src: &mut &[u8], width: usize, n: usize) -> Vec<i64> {
    let (buf, tail) = src.split_at(width * n);
    *src = tail;
    buf.chunks_exact(width)
        .map(|b| match width {
            1 => b[0] as i8 as i64,
            2 => i16::from_le_bytes(b.try_into().unwrap()) as i64,
            _ => i32::from_le_bytes(b.try_into().unwrap()) as i64,
        })
        .collect()
}
pub(super) fn checked(v: i64, b: u32) -> Result<i64> {
    if (-(1i64 << (b - 1))..1i64 << (b - 1)).contains(&v) {
        Ok(v)
    } else {
        Err("activation out of range".into())
    }
}
pub(super) fn norm(data: &[i64], gain: &[i64]) -> Result<Vec<i64>> {
    let mut v = Vec::with_capacity(data.len());
    for row in data.chunks_exact(gain.len()) {
        let z = row.iter().map(|a| a * a).sum::<i64>() * (4096 / gain.len() as i64) + 4295;
        let root = z.isqrt();
        let scale = (((128 * 1024i64) << 14) + root) / (2 * root);
        for (&a, &g) in row.iter().zip(gain) {
            let q = (i128::from(a) * i128::from(g) * i128::from(scale) + (1 << 23)) >> 24;
            v.push(checked(q.try_into()?, 24)?)
        }
    }
    Ok(v)
}
pub(super) fn rotate(x: &[i64], trig: &[i64], pos: usize) -> Result<[i64; C]> {
    let mut dst = [0; C];
    for i in 0..C {
        let k = pos * 64 + i % 64;
        let s = trig[trig.len() / 2 + k] * if i < 64 { -1 } else { 1 };
        dst[i] = checked((x[i] * trig[k] + x[i ^ 64] * s + 8) >> 4, 24)?;
    }
    Ok(dst)
}
pub(super) struct Block {
    layout: Layout,
    x: Vec<i64>,
    last: usize,
    q: Vec<i64>,
    k: Vec<i64>,
    num: Vec<i64>,
    mass: Vec<i64>,
    att: Vec<i64>,
    o: Vec<i64>,
    post: Vec<i64>,
    gate: Vec<i64>,
    up: Vec<i64>,
    gated: Vec<i64>,
    down: Vec<i64>,
}
pub(super) fn parse_block(mut data: &[u8]) -> Result<Block> {
    let layout = Layout::from_ids(data)?;
    let slots_count = layout.slots;
    if data.len() != layout.output + 4 * K {
        return Err("block length".into());
    }
    let ids = take(&mut data, 4, K);
    let keys = ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    if keys.len() != slots_count || keys[0] < 0 || keys[slots_count - 1] >= 151936 {
        return Err("ID mapping".into());
    }
    let slots = ids
        .iter()
        .map(|id| keys.binary_search(id).unwrap())
        .collect::<Vec<_>>();
    let last = slots[K - 1];
    let emb = take(&mut data, 2, slots_count * K);
    let x = norm(&emb, &take(&mut data, 4, K))?;
    if x.as_chunks::<K>()
        .0
        .iter()
        .any(|row| row.iter().map(|v| v * v).sum::<i64>() >= 1 << 29)
    {
        return Err("input norm".into());
    }
    let gq = take(&mut data, 4, C);
    let gk = take(&mut data, 4, C);
    let go = take(&mut data, 4, K);
    let trig = take(&mut data, 1, 2 * K * 64);
    let exp = take(&mut data, 1, 4096);
    if exp.iter().any(|&x| x < 0) || exp[0] != 127 || trig.iter().any(|x| x.abs() > 16) {
        return Err("angle or exponent".into());
    }
    let silu = take(&mut data, 2, 513);
    let q = take(&mut data, 2, 2 * K);
    let k = take(&mut data, 2, slots_count * K);
    let num = take(&mut data, 4, 2 * K);
    let o = take(&mut data, 4, K);
    let gate = take(&mut data, 4, 3 * K);
    let up = take(&mut data, 4, 3 * K);
    let down = take(&mut data, 4, K);
    let output = take(&mut data, 4, K);
    let qn = norm(&q, &gq)?;
    let kn = norm(&k, &gk)?;
    let mut mass = vec![0; HEADS * slots_count];
    let mut att = Vec::with_capacity(2 * K);
    for kv in 0..8 {
        let qr = [
            rotate(&qn[kv * 256..], &trig, K - 1)?,
            rotate(&qn[kv * 256 + C..], &trig, K - 1)?,
        ];
        let mut scores = [[0i64; K]; 2];
        for (p, &s) in slots.iter().enumerate() {
            let key = rotate(&kn[s * K + kv * C..], &trig, p)?;
            for h in 0..2 {
                scores[h][p] = key.iter().zip(qr[h]).map(|(&x, y)| x * y).sum()
            }
        }
        for (b, a) in scores.iter().enumerate() {
            let head = kv * 2 + b;
            let peak = *a.iter().max().unwrap();
            let row = &mut mass[head * slots_count..(head + 1) * slots_count];
            for (&s, &z) in slots.iter().zip(a) {
                row[s] += exp[((peak - z) >> 20).min(4095) as usize]
            }
            let den: i64 = row.iter().sum();
            if den <= 0 {
                return Err("attention denominator".into());
            }
            for &y in &num[head * C..(head + 1) * C] {
                att.push(checked((2 * y + den).div_euclid(2 * den), 24)?)
            }
        }
    }
    let mut res = Vec::new();
    for i in 0..K {
        let r = checked(emb[last * K + i] + ((o[i] + 512) >> 10), 24)?;
        res.push(r);
        if checked(r + ((down[i] + 512) >> 10), 24)? != output[i] {
            return Err("output residual".into());
        }
    }
    let post = norm(&res, &go)?;
    let mut gated = Vec::new();
    for (&a, &b) in gate.iter().zip(&up) {
        let g = checked((a + 32768) >> 16, 14)?;
        let f = silu[(g.clamp(-256, 256) + 256) as usize] + (g - 256).max(0);
        gated.push(checked((f * checked((b + 512) >> 10, 20)? + 8) >> 4, 30)?);
    }
    Ok(Block {
        layout,
        x,
        last,
        q,
        k,
        num,
        mass,
        att,
        o,
        post,
        gate,
        up,
        gated,
        down,
    })
}
impl Block {
    // K and Q supply rounded values to the verifier. Only V needs upper cells.
    pub(super) fn digits(&self, w: &[i64]) -> Result<Vec<F>> {
        let layout = self.layout;
        let slots_count = layout.slots;
        let mut d = vec![F::zero(); 1 << layout.vars];
        for t in 0..4 {
            for s in 0..slots_count {
                if t < 2 && s != self.last {
                    continue;
                }
                for i in 0..K {
                    let offset = t * DIMS + i * K;
                    let a: i64 = w[offset..offset + K]
                        .iter()
                        .zip(&self.x[s * K..])
                        .map(|(a, b)| a * b)
                        .sum();
                    let z = a + 512;
                    if !(-(1 << 27)..1 << 27).contains(&z) {
                        return Err("projection bound".into());
                    }
                    let start = match t {
                        3 => 10 * s,
                        2 if self.k[s * K + i] == z >> 10 => layout.v_end + 4 * s,
                        0 | 1 if self.q[t * K + i] == z >> 10 => layout.k_end + 4 * t,
                        _ => return Err("declared K/Q mismatch".into()),
                    };
                    for j in 0..if t == 3 { 10 } else { 4 } {
                        let bias = if j == 3 { 1 } else { 4 };
                        d[(start + j) * K + i] = scalar((((z + (1 << 27)) >> SHIFT[j]) & (2 * bias - 1)) - bias)
                    }
                }
            }
        }
        Ok(d)
    }
}

impl Block {
    pub(super) fn same_inputs(&self, v: &Self) -> bool {
        self.mass == v.mass && self.att == v.att && self.post == v.post && self.gated == v.gated
    }
}

pub(super) fn reduce_block(
    ch: &mut impl ProofChannel,
    stmt: &[u8],
    input: Option<(&[i64], &[F], &[i64])>,
) -> Result<Ends> {
    let z = parse_block(stmt)?;
    let layout = z.layout;
    let slots_count = layout.slots;
    let planes = 1 << (layout.vars - 10);
    let r: Vec<E> = ext_challenges(ch, site(0, 1), 10)?;
    let h: Vec<E> = ext_challenges(
        ch,
        site(0, 2),
        slots_count.next_power_of_two().ilog2().max(1) as usize,
    )?;
    let tau: Vec<E> = ext_challenges(ch, site(0, 3), layout.vars)?;
    let tags: Vec<E> = ext_challenges(ch, site(0, 4), 30)?;
    let (beta, gamma) = (tags[28], tags[29]);
    let (a, b) = (sc::equality(&r), sc::equality(&h));
    let ac = sc::equality(&r[..7]);
    let live = b[..slots_count].iter().copied().fold(E::zero(), |s, y| s + y);
    let sx = weighted(&z.x, &b, K);
    let mut xp = vec![E::zero(); 16 * K];
    for t in 0..15 {
        let (mix, v): (usize, &[i64]) = match t {
            0 | 1 => (t, &z.x[z.last * K..]),
            2 | 3 => {
                for j in 0..K {
                    xp[t * K + j] = tags[t] * sx[j]
                }
                continue;
            }
            4 | 5 => (4, &z.att[(t - 4) * K..]),
            6..=11 => (t - 1, &z.post),
            _ => (11, &z.gated[(t - 12) * K..]),
        };
        for j in 0..K {
            xp[t * K + j] = tags[mix] * ext(scalar(v[j]))
        }
    }
    let read = |v: &[i64], weights: &[E]| {
        v.iter()
            .zip(weights)
            .fold(E::zero(), |s, (&c, &f)| s + f * ext(scalar(c)))
    };
    let mut goal = tags[3] * ext(scalar(A0)) * live;
    goal += tags[2] * (ext(scalar(1024)) * dot(&weighted(&z.k, &b, K), &a) + ext(scalar(292)) * live);
    for (t, &tag) in tags[..2].iter().enumerate() {
        goal += tag * (ext(scalar(1024)) * read(&z.q[t * K..], &a) + ext(scalar(292)))
    }
    goal += tags[4] * read(&z.o, &a) + tags[11] * read(&z.down, &a);
    for t in 0..3 {
        goal += tags[5 + t] * read(&z.gate[t * K..], &a) + tags[8 + t] * read(&z.up[t * K..], &a);
    }
    let mut mass = vec![E::zero(); 8 * slots_count];
    for head in 0..16 {
        let weights = &z.mass[head * slots_count..(head + 1) * slots_count];
        let factor = tags[12 + head];
        for s in 0..slots_count {
            mass[s * 8 + head / 2] += factor * ext(scalar(weights[s]))
        }
        goal += factor * (read(&z.num[head * C..], &ac) - ext(scalar(Y0 * weights.iter().sum::<i64>())));
    }
    let mut lo = vec![E::zero(); planes];
    let mut hi = vec![E::zero(); planes * 8];
    let mut offset = lo.clone();
    let mut quad = lo.clone();
    for u in 0..planes {
        let (j, c) = if u < layout.v_end {
            let j = u % 10;
            let s = u / 10;
            if j >= 4 {
                for k in 0..8 {
                    hi[u * 8 + k] = ext(scalar(1 << (SHIFT[j] - 10))) * mass[8 * s + k]
                }
            }
            (j, tags[3] * b[s])
        } else if u < layout.k_end {
            ((u - layout.v_end) % 4, tags[2] * b[(u - layout.v_end) / 4])
        } else if u < layout.q_end {
            ((u - layout.k_end) % 4, tags[(u - layout.k_end) / 4])
        } else {
            quad[u] = gamma;
            continue;
        };
        lo[u] = -c * ext(scalar(1 << SHIFT[j]));
        if j == 3 {
            offset[u] = gamma;
            quad[u] = gamma
        }
    }
    let u = input.map(|(w, d, _)| {
        let w = w
            .as_chunks::<DIMS>()
            .0
            .iter()
            .flat_map(|tile| weighted(tile, &a, K))
            .collect::<Vec<_>>();
        (w, d)
    });
    let p = Parts {
        r,
        tau,
        beta,
        goal,
        xp,
        quad,
        forms: vec![(a, lo), (ac, hi), (vec![E::one(); K], offset)],
        query: vec![],
    };
    finish(ch, p, true, u)
}
