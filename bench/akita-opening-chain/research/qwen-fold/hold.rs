//! Only the prover can supply these short integer matrices. They have no
//! role in the public encoding and live for exactly one request.
use super::*;
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct Retained {
    active: bool,
    norms: bool,
    check: bool,
    saved: VecDeque<Short>,
}

struct Short {
    width: usize,
    low: Vec<i16>,
    // A dense table stores each raw i32 here and leaves low empty.
    // Otherwise encode an exception as a 21-bit offset and 9-bit high part.
    high: Vec<u32>,
}

impl Short {
    #[cfg(any(test, feature = "metal"))]
    fn new(a: &[i64], width: usize) -> Result<Self> {
        if a.is_empty()
            || a.len() > 1 << 21
            || !a.len().is_multiple_of(width)
            || a.len() / width > 1024
            || a.iter().any(|&v| !(-(1 << 23)..1 << 23).contains(&v))
        {
            return Err("retained input outside signed 24-bit shape".into());
        }
        let mut low = Vec::with_capacity(a.len());
        let mut high = Vec::new();
        for (idx, &x) in a.iter().enumerate() {
            let l = x as i16;
            low.push(l);
            if i64::from(l) != x {
                let h = (x - i64::from(l)) >> 16;
                high.push((idx as u32) << 9 | (h + 128) as u32);
                if 2 * high.len() >= a.len() {
                    return Ok(Self {
                        width,
                        low: Vec::new(),
                        high: a.iter().map(|&v| v as u32).collect(),
                    });
                }
            }
        }
        Ok(Self { width, low, high })
    }

    fn project(&self, eq: &[E], rows: usize, width: usize) -> Result<Vec<E>> {
        let dense = self.low.is_empty();
        let n = if dense { self.high.len() } else { self.low.len() };
        if self.width != width || rows * width != n || eq.len() < rows {
            return Err("incorrect retained projection shape".into());
        }
        if dense {
            let mut r = vec![E::zero(); width];
            for (line, &w) in self.high.chunks_exact(width).zip(eq) {
                for (z, &x) in r.iter_mut().zip(line) {
                    *z += ext(scalar(i64::from(x as i32))) * w;
                }
            }
            return Ok(r);
        }
        let mut s = vec![[0i64; 4]; width];
        for (line, w) in self.low.chunks_exact(width).zip(eq) {
            let [a, b] = w.coeffs.map(|v| v.to_canonical_u64());
            let c = [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32].map(i64::from);
            for (t, &x) in s.iter_mut().zip(line) {
                for j in 0..4 {
                    t[j] += i64::from(x) * c[j]
                }
            }
        }
        let reduce = |l, h| {
            let v: i128 = i128::from(l) + (i128::from(h) << 32);
            F::from_u64(v.rem_euclid((1i128 << 64) - 59) as u64)
        };
        let mut out = s
            .iter()
            .map(|&[a, b, c, d]| E::new(reduce(a, b), reduce(c, d)))
            .collect::<Vec<_>>();
        for &word in &self.high {
            let i = (word >> 9) as usize;
            let correction = (i64::from(word & 511) - 128) << 16;
            out[i % width] += ext(scalar(correction)) * eq[i / width]
        }
        Ok(out)
    }
}

impl Retained {
    #[cfg(feature = "metal")]
    pub(super) fn new() -> Result<Self> {
        let (active, norms, check) = match std::env::var("AKITA_HOLD").as_deref() {
            Ok("stock") | Err(std::env::VarError::NotPresent) => (false, false, false),
            Ok("attention") => (true, false, false),
            Ok("full") => (true, true, false),
            Ok("check") => (true, true, true),
            _ => return Err("AKITA_HOLD expects stock, attention, full or check".into()),
        };
        Ok(Self {
            active,
            norms,
            check,
            saved: VecDeque::new(),
        })
    }

    #[cfg(feature = "metal")]
    pub(super) fn save(&mut self, a: &[i64], width: usize) -> Result<()> {
        if self.active && (width == 2 * K || self.norms) {
            self.saved.push_back(Short::new(a, width)?)
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    pub(super) fn report(&self) {
        if !self.active {
            return;
        }
        let sum = |f: fn(&Short) -> usize| self.saved.iter().map(f).sum::<usize>();
        let words = sum(|x| x.low.len());
        let extra = sum(|x| x.high.len());
        let allocated = sum(|x| x.low.capacity() * 2 + x.high.capacity() * 4);
        eprintln!(
            "retained tables {} low {} extra {} dense {} payload {} allocated {} check {}",
            self.saved.len(),
            words,
            extra,
            self.saved.iter().filter(|x| x.low.is_empty()).count(),
            words * 2 + extra * 4,
            allocated,
            self.check
        );
    }

    pub(super) fn project(
        &mut self,
        b: &[E],
        rows: usize,
        width: usize,
        f: impl FnOnce() -> Result<Vec<i64>>,
    ) -> Result<Vec<E>> {
        if !self.active || (width == K && !self.norms) {
            return Ok(weighted(&f()?, b, width));
        }
        let values = self
            .saved
            .pop_front()
            .ok_or("missing retained table")?
            .project(b, rows, width)?;
        if self.check && values != weighted(&f()?, b, width) {
            return Err("retained row projection disagrees with recomputation".into());
        }
        Ok(values)
    }
    pub(super) fn finish(self) -> Result<()> {
        if !self.saved.is_empty() {
            return Err("unconsumed retained input".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_extremes() {
        let eq = (0..1024)
            .map(|i| E::new(F::from_u64(u64::MAX - 59 - i), F::from_u64((1 << 60) + i)))
            .collect::<Vec<_>>();
        for dense in [false, true] {
            let mut a = vec![-32768; 4096];
            for i in (0..4096).step_by(if dense { 4 } else { 1024 }) {
                a[i..i + 4].copy_from_slice(&[-(1 << 23), (1 << 23) - 1, 32768, -32769]);
            }
            let h = Short::new(&a, 4).unwrap();
            assert_eq!(h.low.is_empty(), dense);
            assert_eq!(h.project(&eq, 1024, 4).unwrap(), weighted(&a, &eq, 4));
            assert!(h.project(&eq[..1023], 1024, 4).is_err());
        }
        assert!(Short::new(&[1 << 23], 1).is_err());
        assert!(Short::new(&[0; 1025], 1).is_err());
    }
}
