//! Reader for the prepared Q40 device transcript. Each stage absorbs all preceding bytes.
use crate::{
    check,
    policy::{Policy, Request},
    Result,
};
use jolt_field::{One, Ring, Zero};
use qwen3_akita::{Joint, Query, E, F, P};
use rayon::prelude::*;
use sha3::digest::{ExtendableOutput, XofReader};
use sha3::{Digest, Sha3_256};
use shake::Shake256;
pub const MAGIC: &[u8; 8] = b"Q4Head38";
pub const PAIR: &[u8; 8] = b"Q4Pair38";
pub const MAX_PACKET: usize = 96 << 20;
const STRIPES: usize = 1024;

pub fn num(x: i64) -> E {
    let y = F::from_u64(x.unsigned_abs());
    E::new(if x < 0 { -y } else { y }, F::zero())
}
pub fn scale(a: E, x: i64) -> E {
    let t = F::from_u64(x.unsigned_abs());
    let p = E::new(a.coeffs[0] * t, a.coeffs[1] * t);
    if x < 0 {
        -p
    } else {
        p
    }
}
pub fn line(a: E, b: E, t: E) -> E {
    a + (b - a) * t
}
pub fn dot(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(E::zero(), |s, (&x, &y)| s + x * y)
}
pub fn eq(point: &[E]) -> Vec<E> {
    let mut a = Vec::with_capacity(1 << point.len());
    a.push(E::one());
    for &r in point {
        let n = a.len();
        for i in 0..n {
            let y = a[i] * r;
            a[i] -= y;
            a.push(y);
        }
    }
    a
}
pub fn eq_at(p: &[E], q: &[E]) -> E {
    assert_eq!(p.len(), q.len());
    p.iter().zip(q).fold(E::one(), |a, (&u, &v)| {
        a * ((E::one() - u) * (E::one() - v) + u * v)
    })
}

pub fn input(r: &Request) -> Vec<u8> {
    let (p, s, k) = match r.policy {
        Policy::Greedy => (0, 0, 0),
        Policy::Sample { seed, key } => (1, seed, key),
    };
    let mut v: Vec<u8> = [
        r.prompt.len() as u32,
        r.response.len() as u32,
        r.limit as u32,
        p,
        s,
        k,
    ]
    .into_iter()
    .chain(r.prompt.iter().chain(&r.response).copied())
    .flat_map(u32::to_le_bytes)
    .collect();
    v.resize(4 * (1024 + 8), 0);
    v
}
fn seal(bytes: &[u8]) -> [u8; 32] {
    let stride = 8 * bytes.len().div_ceil(8 * STRIPES);
    let leaves: Vec<_> = (0..STRIPES)
        .into_par_iter()
        .map(|i| {
            let j = (i * stride).min(bytes.len());
            let mut h = Sha3_256::new();
            h.update(b"Q4Leaf01");
            h.update(&bytes[j..(j + stride).min(bytes.len())]);
            h.finalize()
        })
        .collect();
    let mut h = Sha3_256::new();
    h.update(b"Q4Lead01");
    h.update((bytes.len() as u64).to_le_bytes());
    for v in leaves {
        h.update(v)
    }
    h.finalize().into()
}
fn expand(parts: &[&[u8]]) -> impl XofReader {
    let mut h = Shake256::default();
    for p in parts {
        sha3::digest::Update::update(&mut h, p)
    }
    h.finalize_xof()
}
fn sample(mut stream: impl XofReader, out: &mut [E]) {
    let mut valid = || loop {
        let mut raw = [0; 8];
        stream.read(&mut raw);
        let v = u64::from_le_bytes(raw);
        if v < P {
            break F::from_u64(v);
        }
    };
    for elem in out {
        *elem = E::new(valid(), valid())
    }
}

pub struct Wire<'a> {
    src: &'a [u8],
    off: usize,
    absorbed: usize,
    chain: [u8; 32],
}
impl<'a> Wire<'a> {
    pub fn open(pin: &[u8; 32], r: &Request, src: &'a [u8], second: bool) -> Result<Self> {
        check(
            src.len() <= MAX_PACKET && src.starts_with(MAGIC),
            "proof domain",
        )?;
        let mut h = Sha3_256::new();
        h.update(if second { b"Q4Twin38" } else { MAGIC });
        h.update(pin);
        h.update(input(r));
        Ok(Self {
            src,
            off: 8,
            absorbed: 0,
            chain: h.finalize().into(),
        })
    }
    pub fn position(&self) -> usize {
        self.off
    }
    pub fn finish(self) -> Result<()> {
        check(self.off == self.src.len(), "trailing data")
    }
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.off.checked_add(n).ok_or("packet size")?;
        let v = self.src.get(self.off..end).ok_or("truncated proof")?;
        self.off = end;
        Ok(v)
    }
    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into()?))
    }
    pub fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into()?))
    }
    pub fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.bytes(8)?.try_into()?))
    }
    pub fn field(&mut self) -> Result<E> {
        let mut z = [F::zero(); 2];
        for v in &mut z {
            let t = self.i64()? as u64;
            check(t < P, "noncanonical field")?;
            *v = F::from_u64(t)
        }
        Ok(E::new(z[0], z[1]))
    }
    pub fn fields(&mut self, s: &mut [E]) -> Result<()> {
        for v in s {
            *v = self.field()?
        }
        Ok(())
    }
    pub fn take(&mut self, n: usize) -> Result<Vec<E>> {
        (0..n).map(|_| self.field()).collect()
    }
    pub fn guarded(&mut self, early: bool) -> Result<Vec<E>> {
        check((self.absorbed == 0) == early, "priced draw order")?;
        let _ = self.draw(0);
        let raw = self.bytes(16)?;
        let nonce = &raw[..8];
        check(
            raw[..4] != [255; 4] && raw[4..].iter().all(|&v| v == 0),
            "work encoding",
        )?;
        let (domain, bits) = if early {
            (b"Q4Bits24", 24)
        } else {
            (b"Q4Hist22", 22)
        };
        let mut stream = expand(&[domain, &self.chain, nonce]);
        let mut work = [0u8; 8];
        stream.read(&mut work);
        check(
            u64::from_le_bytes(work) & ((1u64 << bits) - 1) == 0,
            "work predicate",
        )?;
        self.absorbed = self.off;
        stream.read(&mut self.chain);
        let mut out = vec![E::zero(); if early { 2 } else { 1 }];
        sample(stream, &mut out);
        Ok(out)
    }
    pub fn draw(&mut self, n: usize) -> Vec<E> {
        let data = &self.src[self.absorbed..self.off];
        let leaf;
        let msg = if self.absorbed == 0 {
            leaf = seal(data);
            &leaf[..]
        } else {
            data
        };
        self.absorbed = self.off;
        let mut stream = expand(&[
            b"Q4Step01",
            &self.chain,
            &(n as u64).to_le_bytes(),
            &(msg.len() as u64).to_le_bytes(),
            msg,
        ]);
        stream.read(&mut self.chain);
        let mut out = vec![E::zero(); n];
        if n <= 6 {
            sample(stream, &mut out)
        } else {
            out.par_chunks_mut(8).enumerate().for_each(|(i, b)| {
                sample(
                    expand(&[b"Q4Bulk01", &self.chain, &((i + 1) as u64).to_le_bytes()]),
                    b,
                );
            })
        }
        out
    }
    pub fn coin(&mut self) -> E {
        self.draw(1)[0]
    }
    pub fn reduce(&mut self, mut goal: E, bits: usize, degree: usize) -> Result<(Vec<E>, E)> {
        let mut point = Vec::with_capacity(bits);
        for _ in 0..bits {
            let mut m = [E::zero(); 3];
            self.fields(&mut m[..degree])?;
            let r = self.coin();
            point.push(r);
            goal = evaluate(goal, m, r, degree);
        }
        Ok((point, goal))
    }
    pub fn verify_groups(&mut self, joint: &Joint, mut groups: [(&[u8], Query); 3]) -> Result<()> {
        let high = self.draw(10);
        let session = self.draw(2);
        for (i, (_, q)) in groups.iter_mut().enumerate() {
            let y = match i {
                0 => &high[..8],
                1 => &high[8..8],
                _ => &high[8..],
            };
            check(q.values.len() == 1 << y.len(), "query width")?;
            if !y.is_empty() {
                q.values = vec![dot(&eq(y), &q.values)];
                q.point.extend_from_slice(y)
            }
        }
        let binding: Vec<u8> = session
            .iter()
            .flat_map(|x| x.coeffs)
            .flat_map(|z| z.to_canonical_u64().to_le_bytes())
            .collect();
        let n = self.u32()? as usize;
        check(n <= 1 << 23, "native frame")?;
        joint.verify(groups, &binding, self.bytes(n)?)
    }
}
pub fn evaluate(goal: E, msg: [E; 3], r: E, degree: usize) -> E {
    let [a, b, c] = msg;
    let curvature = if degree == 2 {
        b
    } else {
        b + (r + E::one()) * c
    };
    a + r * (goal - a - a) + r * (r - E::one()) * curvature
}
