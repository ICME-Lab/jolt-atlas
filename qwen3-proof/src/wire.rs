//! Versioned, append-only Fiat–Shamir transcript for the application.
//! Fixed counts are derived from the public statement. Variable-length
//! advice is prefixed by u32 and bounded before allocation.
use crate::{
    check,
    pcs::{E, F, P},
    Result,
};
use jolt_field::{One, Ring, Zero};
use sha3::digest::{ExtendableOutput, XofReader};
use sha3::{Digest, Sha3_256};
use shake::Shake256;
pub const MAGIC: &[u8] = b"Q3once24-proof-2\0";
pub const MAX_PACKET: usize = 192 << 20;

pub fn hash(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha3_256::new();
    for x in parts {
        h.update((x.len() as u64).to_le_bytes());
        h.update(x)
    }
    h.finalize().into()
}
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

pub struct Wire {
    data: Vec<u8>,
    cursor: usize,
    absorbed: usize,
    chain: [u8; 32],
    pub author: bool,
    pub device: bool,
    pub(crate) vectors: bool,
    pub(crate) expected_lead: Option<usize>,
}
impl Wire {
    pub fn new(pin: &str, request: &[u8], input: Option<Vec<u8>>) -> Result<Self> {
        let author = input.is_none();
        let data = input.unwrap_or_else(|| MAGIC.to_vec());
        check(
            data.starts_with(MAGIC) && data.len() <= MAX_PACKET,
            "proof format or length",
        )?;
        Ok(Self {
            data,
            cursor: MAGIC.len(),
            absorbed: 0,
            chain: hash(&[MAGIC, pin.as_bytes(), request]),
            author,
            device: false,
            vectors: false,
            expected_lead: None,
        })
    }
    pub fn device(pin: &str, r: &crate::policy::Request, data: Vec<u8>) -> Result<Self> {
        Self::lane(pin, r, data, crate::device::Lane::Original, None)
    }
    pub(crate) fn lane(
        pin: &str,
        r: &crate::policy::Request,
        data: Vec<u8>,
        lane: crate::device::Lane,
        expected_lead: Option<usize>,
    ) -> Result<Self> {
        let chain = crate::device::init(pin, r, &data, lane)?;
        Ok(Self {
            data,
            cursor: crate::device::MAGIC.len(),
            absorbed: 0,
            chain,
            author: false,
            device: true,
            vectors: lane != crate::device::Lane::Original,
            expected_lead,
        })
    }
    pub fn position(&self) -> usize {
        self.cursor
    }
    pub fn finish(self) -> Result<Vec<u8>> {
        check(self.cursor == self.data.len(), "trailing proof bytes")?;
        Ok(self.data)
    }
    pub fn fixed(&mut self, size: usize, src: &[u8]) -> Result<&[u8]> {
        let end = self.cursor.checked_add(size).ok_or("packet overflow")?;
        check(end <= MAX_PACKET, "oversized packet")?;
        if self.author {
            check(src.len() == size, "author size")?;
            self.data.extend_from_slice(src)
        }
        let v = self.data.get(self.cursor..end).ok_or("truncated proof")?;
        self.cursor = end;
        Ok(v)
    }
    pub fn u32(&mut self, v: u32) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.fixed(4, &v.to_le_bytes())?.try_into()?,
        ))
    }
    pub fn frame(&mut self, b: &[u8], limit: usize) -> Result<Vec<u8>> {
        let n = self.u32(b.len().try_into()?)? as usize;
        check(n <= limit, "frame size")?;
        Ok(self.fixed(n, b)?.to_vec())
    }
    pub fn field(&mut self, x: E) -> Result<E> {
        let mut z = [F::zero(); 2];
        for (v, y) in z.iter_mut().zip(x.coeffs) {
            let w = u64::from_le_bytes(
                self.fixed(8, &y.to_canonical_u64().to_le_bytes())?
                    .try_into()?,
            );
            check(w < P, "noncanonical field element")?;
            *v = F::from_u64(w);
        }
        Ok(E::new(z[0], z[1]))
    }
    pub fn fields(&mut self, s: &mut [E]) -> Result<()> {
        for v in s {
            *v = self.field(*v)?;
        }
        Ok(())
    }
    pub fn bind(&mut self, tag: &[u8]) -> [u8; 32] {
        self.chain = hash(&[&self.chain, tag, &self.data[self.absorbed..self.cursor]]);
        self.absorbed = self.cursor;
        self.chain
    }
    pub fn draw(&mut self, n: usize) -> Vec<E> {
        if self.device {
            let out = crate::device::challenge(
                &mut self.chain,
                &self.data[self.absorbed..self.cursor],
                self.absorbed == 0,
                n,
                self.vectors,
            );
            self.absorbed = self.cursor;
            return out;
        }
        let seed = self.bind(&(n as u64).to_le_bytes());
        let mut h = Shake256::default();
        sha3::digest::Update::update(&mut h, &seed);
        let mut stream = h.finalize_xof();
        let mut sample = || loop {
            let mut b = [0; 8];
            stream.read(&mut b);
            let z = u64::from_le_bytes(b);
            if z < P {
                break F::from_u64(z);
            }
        };
        (0..n).map(|_| E::new(sample(), sample())).collect()
    }
    pub fn coin(&mut self) -> E {
        self.draw(1)[0]
    }
    /// Send f(0), [x²]f, optionally [x³]f. f(1) is implied by the running claim.
    pub fn round(&mut self, claim: &mut E, mut msg: [E; 3], degree: usize) -> Result<E> {
        self.fields(&mut msg[..degree])?;
        let r = self.coin();
        *claim = evaluate(*claim, msg, r, degree);
        Ok(r)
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn framing_and_binding() {
        let mut p = Wire::new("pin", b"request", None).unwrap();
        let a = p.coin();
        let x = p.field(num(-7)).unwrap();
        let b = p.draw(2);
        let bytes = p.finish().unwrap();
        let mut v = Wire::new("pin", b"request", Some(bytes.clone())).unwrap();
        assert_eq!(a, v.coin());
        assert_eq!(v.field(E::zero()).unwrap(), x);
        assert_eq!(b, v.draw(2));
        v.finish().unwrap();
        let mut other = Wire::new("pin", b"change", Some(bytes.clone())).unwrap();
        assert_ne!(a, other.coin());
        assert!(other.finish().is_err());
        let mut bad = bytes.clone();
        bad[MAGIC.len()..][..8].copy_from_slice(&P.to_le_bytes());
        assert!(Wire::new("pin", b"request", Some(bad))
            .unwrap()
            .field(x)
            .is_err());
        let mut short = bytes;
        short.pop();
        assert!(Wire::new("pin", b"request", Some(short))
            .unwrap()
            .field(x)
            .is_err());
    }
    #[test]
    fn cubic() {
        let r = num(-11);
        let f = |x: E| num(2) + x * (num(3) + x * (num(-5) + x * num(7)));
        assert_eq!(
            f(r),
            evaluate(f(num(0)) + f(num(1)), [num(2), num(-5), num(7)], r, 3)
        );
        let p = [num(-2), num(5), num(11)];
        let q = [num(4), num(-4), num(6)];
        assert_eq!(eq_at(&p, &q), dot(&eq(&p), &eq(&q)));
    }
}
