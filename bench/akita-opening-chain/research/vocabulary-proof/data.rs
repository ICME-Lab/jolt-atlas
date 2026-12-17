// I0565. Public directions, proposed prefix and registered score coordinates.
type Config = Signed<12>;
type Point = (Vec<E>, E);
const K: usize = 1024;
const V: usize = 151936;
const M: usize = V.div_ceil(K);
const PAD: usize = M * K;
const TAG: &[u8] = b"atlas/akita/once24/ordered-vocabulary/v1";
const DIRECT: u8 = 0;
const DYADIC: u8 = 1;
const EXACT: u8 = 2;
const AFFINE: u8 = 3;
const SMALL: u8 = 4;
const SAME: u8 = 5;
fn plain(mode: u8) -> bool {
    mode == DIRECT || mode == SAME
}
fn step(mode: u8) -> i64 {
    if mode == DIRECT {
        786432
    } else {
        524288
    }
}
fn shape(mode: u8) -> usize {
    if mode == SMALL {
        16
    } else {
        32
    }
}
fn ensure(b: bool, message: &'static str) -> Result<()> {
    if b {
        Ok(())
    } else {
        Err(message.into())
    }
}
fn get<const N: usize>(s: &mut &[u8]) -> Result<[u8; N]> {
    let mut b = [0; N];
    s.read_exact(&mut b)?;
    Ok(b)
}
fn uint(s: &mut &[u8]) -> Result<usize> {
    Ok(u32::from_le_bytes(get(s)?) as usize)
}
fn done(s: &[u8]) -> Result<()> {
    ensure(s.is_empty(), "trailing public bytes")
}
fn check_model(meta: &[u8]) -> Result<(Vec<i32>, Vec<i32>)> {
    ensure(meta.len() == 2 * (K + V), "model metadata")?;
    let g: Vec<_> = meta[..2 * K]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&v| i16::from_le_bytes(v) as i32)
        .collect();
    let r: Vec<_> = meta[2 * K..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&v| u16::from_le_bytes(v) as i32)
        .collect();
    ensure(
        g.iter().all(|v| v.abs() <= 15680) && r.iter().all(|&v| v <= 2048),
        "model bound",
    )?;
    Ok((g, r))
}
fn weights(meta: &[u8]) -> Result<Vec<i16>> {
    let (_, radius) = check_model(meta)?;
    let data = fs::read("private/W")?;
    ensure(data.len() == 2 * K * V, "weight length")?;
    let mut w: Vec<_> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| i16::from_le_bytes(b))
        .collect();
    ensure(
        w.par_chunks_exact(K).zip(&radius).all(|(x, &r)| {
            x.iter().map(|&v| i64::from(v).pow(2)).sum::<i64>() <= i64::from(r).pow(2)
        }),
        "weight radius",
    )?;
    w.resize(PAD * K, 0);
    Ok(w)
}
struct Header {
    u: i32,
    ids: Vec<usize>,
    last: i32,
}
impl Header {
    fn cap(&self, id: usize) -> i64 {
        let level = self
            .u
            .min(self.last - i32::from(id < *self.ids.last().unwrap()));
        i64::from(level) * 1048576 + 524287
    }
}
struct Data {
    mode: u8,
    n: usize,
    q: Vec<i32>,
    y: Vec<i32>,
    radius: Vec<i32>,
    e: Vec<i32>,
    l: Vec<i32>,
    head: Vec<Header>,
}
type Edge = (usize, i64);
fn score(w: &[i16], y: &[i32], pos: usize) -> i64 {
    w[(pos % V) * K..][..K]
        .iter()
        .zip(&y[(pos / V) * K..])
        .map(|(&u, &v)| i64::from(u) * i64::from(v))
        .sum()
}
fn ranked(prev: (i32, usize), next: (i32, usize)) -> bool {
    prev.0 > next.0 || (prev.0 == next.0 && prev.1 < next.1)
}
impl Data {
    fn read(meta: &[u8], mut input: &[u8], mode: u8) -> Result<Self> {
        let (g, radius) = check_model(meta)?;
        let _item = uint(&mut input)?;
        let p = uint(&mut input)?;
        let n = uint(&mut input)?;
        ensure(
            (1..=512).contains(&n) && p > 0 && p + n <= 2048 && mode <= SAME,
            "shape",
        )?;
        for _ in 0..p + n {
            ensure(uint(&mut input)? < V, "token ID")?;
        }
        let s = step(mode);
        let mut q = vec![];
        let mut y = vec![];
        let mut e = vec![];
        for _ in 0..n {
            let (mut hh, mut tt, mut zz) = (0i64, 0i64, 0i64);
            for &v in &g {
                let h = i64::from(i32::from_le_bytes(get(&mut input)?));
                ensure(h.abs() <= 32786, "direction coordinate")?;
                let x = h * i64::from(v);
                let z = (x + s / 2).div_euclid(s);
                hh += h * h;
                tt += z * z;
                zz += (x - s * z).pow(2);
                y.push(x as i32);
                q.push(z as i32);
            }
            ensure(
                hh <= 32786i64.pow(2) && tt <= 1024i64.pow(2),
                "direction radius",
            )?;
            let t = if zz > 0 { (zz - 1).isqrt() / s + 1 } else { 0 };
            ensure(t <= 16 && zz <= (s * t).pow(2), "residual norm")?;
            e.push(t as i32);
        }
        done(input)?;
        Ok(Self {
            mode,
            n,
            q,
            y,
            radius,
            e,
            l: vec![],
            head: vec![],
        })
    }
    fn prefix(&mut self, mut src: &[u8], w: Option<&[i16]>) -> Result<(Vec<u8>, Vec<Edge>)> {
        let mut packet = vec![];
        let mut edges = vec![];
        for t in 0..self.n {
            let [m] = get(&mut src)?;
            let u = i32::from_le_bytes(get(&mut src)?);
            ensure(
                (1..=20).contains(&m) && u.unsigned_abs() <= 1 << 21,
                "prefix size or cap",
            )?;
            packet.push(m);
            packet.extend(u.to_le_bytes());
            let mut ids = vec![];
            let mut prev = (i32::MAX, 0);
            for _ in 0..m {
                let i = uint(&mut src)?;
                ensure(i < V && !ids.contains(&i), "prefix ID")?;
                let pos = t * V + i;
                let raw = match w {
                    Some(a) => score(a, &self.y, pos),
                    None => i64::from_le_bytes(get(&mut src)?),
                };
                ensure(raw.unsigned_abs() <= 1 << 40, "leader lift")?;
                let z = ((raw + 524288) >> 20) as i32;
                ensure(ranked(prev, (z, i)), "leader order")?;
                ids.push(i);
                edges.push((pos, raw));
                prev = (z, i);
                packet.extend((i as u32).to_le_bytes());
                packet.extend(raw.to_le_bytes());
            }
            ensure(u <= prev.0, "prefix ceiling")?;
            let lim = (i64::from(u.min(prev.0 - 1)) * 1048576 + 524287).div_euclid(step(self.mode));
            ensure(lim.abs() <= 1 << 22, "threshold magnitude")?;
            self.l.push(lim as i32);
            self.head.push(Header {
                u,
                ids,
                last: prev.0,
            });
        }
        done(src)?;
        Ok((packet, edges))
    }
    fn extras(
        &self,
        positions: &[usize],
        w: Option<&[i16]>,
        mut src: &[u8],
        edges: &mut Vec<Edge>,
    ) -> Result<Vec<u8>> {
        let mut tail = vec![];
        for &pos in positions {
            let h = &self.head[pos / V];
            let i = pos % V;
            if h.ids.contains(&i) {
                continue;
            }
            let v = match w {
                Some(a) => score(a, &self.y, pos),
                None => i64::from_le_bytes(get(&mut src)?),
            };
            ensure(
                v.unsigned_abs() <= 1 << 40 && v <= h.cap(i),
                "exact ceiling",
            )?;
            edges.push((pos, v));
            tail.extend(v.to_le_bytes());
        }
        done(src)?;
        Ok(tail)
    }
    fn limit(&self, t: usize, i: usize) -> i32 {
        self.l[t] - self.e[t] * self.radius[i]
    }
}
// With integer inputs the sum of absolute products stays below 2^22.
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        a: i32,
        b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        u: *const f32,
        lda: i32,
        v: *const f32,
        ldb: i32,
        beta: f32,
        out: *mut f32,
        ldc: i32,
    );
}
fn project(p: &Data, w: &[f32]) -> Result<Vec<i32>> {
    ensure(w.len() >= K * V && p.q.len() == K * p.n, "matrix shape")?;
    let q: Vec<f32> = p.q.iter().map(|&v| v as f32).collect();
    let mut out = vec![0i32; p.n * V];
    // Reuse the aligned 4-byte buffer for the integer residuals.
    unsafe {
        cblas_sgemm(
            101,
            111,
            112,
            p.n as i32,
            V as i32,
            K as i32,
            1.,
            q.as_ptr(),
            K as i32,
            w.as_ptr(),
            K as i32,
            0.,
            out.as_mut_ptr().cast(),
            V as i32,
        );
    }
    out.par_chunks_mut(V).enumerate().for_each(|(t, row)| {
        for (i, x) in row.iter_mut().enumerate() {
            let a = f32::from_bits(*x as u32);
            assert!(a.abs() <= 2097152. && a == a.trunc());
            *x = p.limit(t, i) - a as i32;
        }
    });
    Ok(out)
}
