//! Exact replay of the public causal attention. The normalizations and
//! rotations have the same range checks as the original scalar path.
use super::*;
use rayon::prelude::*;

type Row = [i32; 128];
pub(super) struct QueryBatch {
    q: Vec<Row>,
    k: Vec<Row>,
    v: Vec<Row>,
    exp: Vec<i32>,
    narrow: Vec<i32>,
    vmax: [i32; 8],
}

fn rotated(x: &[i64], trig: &[i64], heads: usize) -> Result<Vec<Row>> {
    x.as_chunks::<128>()
        .0
        .iter()
        .enumerate()
        .map(|(i, a)| Ok(rotate(a, trig, i / heads)?.map(|z| z as i32)))
        .collect()
}
impl QueryBatch {
    // All entries in q, k, v have already passed signed 24-bit checks.
    // The exponent table belongs to the registered public instance.
    pub(super) fn new(q: Vec<Row>, k: Vec<Row>, v: Vec<Row>, exp: &[i64]) -> Result<Self> {
        if k.is_empty()
            || k.len() > 8 * 1024
            || !k.len().is_multiple_of(8)
            || q.len() != 2 * k.len()
            || v.len() != k.len()
            || exp.len() != 4096
            || exp[0] != 127
            || exp.iter().any(|x| !(0..=127).contains(x))
        {
            return Err("causal attention dimensions or table".into());
        }
        let mut hi = [[0; 128]; 8];
        let mut vmax = [0; 8];
        for (j, (key, val)) in k.iter().zip(&v).enumerate() {
            let h = j % 8;
            for (a, b) in hi[h].iter_mut().zip(key) {
                *a = (*a).max(b.abs());
            }
            vmax[h] = vmax[h].max(val.iter().map(|x| x.abs()).max().unwrap());
        }
        let narrow = q
            .iter()
            .enumerate()
            .map(|(j, x)| {
                let cap: i64 = x
                    .iter()
                    .zip(&hi[j % 16 / 2])
                    .map(|(a, b)| i64::from(a.abs()) * i64::from(*b))
                    .sum();
                i32::from(cap <= i32::MAX as i64)
            })
            .collect();
        Ok(Self {
            q,
            k,
            v,
            exp: exp.iter().map(|z| *z as i32).collect(),
            narrow,
            vmax,
        })
    }
    // An exact independent fallback using integer dot products, contiguous
    // V rows and no table of scores shared between queries.
    // The proof can observe the integer scores before the existing
    // table lookup and consume the exact numerator before rounding.
    pub(super) fn products(
        &self,
        j: usize,
        wide: bool,
        scores: &mut [i64],
        result: &mut [i64],
        observe: impl FnOnce(i64, &[i64]),
    ) -> i64 {
        let n = j / 16 + 1;
        let h = j % 16 / 2;

        let row = &mut scores[..n];
        let x = &self.q[j];
        if !wide && self.narrow[j] != 0 {
            for (i, dot) in row.iter_mut().enumerate() {
                *dot = i64::from(x.iter().zip(&self.k[i * 8 + h]).map(|(a, b)| a * b).sum::<i32>());
            }
        } else {
            for (i, dot) in row.iter_mut().enumerate() {
                *dot = x
                    .iter()
                    .zip(&self.k[i * 8 + h])
                    .map(|(a, b)| i64::from(*a) * i64::from(*b))
                    .sum();
            }
        }
        let peak = *row.iter().max().unwrap();
        observe(peak, row);
        let mut den = 0i64;
        for d in row.iter_mut() {
            *d = i64::from(self.exp[((peak - *d) >> 20).min(4095) as usize]);
            den += *d;
        }
        if !wide && den * i64::from(self.vmax[h]) <= i32::MAX as i64 {
            let mut num = [0i32; 128];
            for (i, &w) in row.iter().enumerate() {
                if w != 0 {
                    for (z, &a) in num.iter_mut().zip(&self.v[i * 8 + h]) {
                        *z += (w as i32) * a;
                    }
                }
            }
            for (dst, z) in result.iter_mut().zip(num) {
                *dst = i64::from(z);
            }
        } else {
            for (i, &w) in row.iter().enumerate() {
                if w != 0 {
                    for (z, &a) in result.iter_mut().zip(&self.v[i * 8 + h]) {
                        *z += w * i64::from(a);
                    }
                }
            }
        }
        den
    }
    fn host(&self, wide: bool) -> Vec<i64> {
        let mut out = vec![0; 128 * self.q.len()];
        out.par_chunks_exact_mut(128).enumerate().for_each(|(j, result)| {
            let den = self.products(j, wide, &mut [0i64; 1024], result, |_, _| {});
            for z in result {
                *z = (2 * *z + den).div_euclid(2 * den);
            }
        });
        out
    }

    #[cfg(feature = "metal")]
    fn metal(&self, wide: bool) -> Result<Vec<i64>> {
        unsafe extern "C" {
            fn integer_attention(
                src: *const u8,
                len: usize,
                q: *const i32,
                k: *const i32,
                v: *const i32,
                exp: *const i32,
                narrow: *const i32,
                vmax: *const i32,
                out: *mut i32,
                rows: u32,
                wide: u32,
            ) -> i32;
        }
        let code = include_bytes!("attention.metal");
        let mut v = vec![i32::MIN; 128 * self.q.len()];
        // The FFI copies the validated slices synchronously. Exactly one
        // output is written per (causal row, query head, channel).
        if unsafe {
            integer_attention(
                code.as_ptr(),
                code.len(),
                self.q.as_ptr().cast(),
                self.k.as_ptr().cast(),
                self.v.as_ptr().cast(),
                self.exp.as_ptr(),
                self.narrow.as_ptr(),
                self.vmax.as_ptr(),
                v.as_mut_ptr(),
                (self.q.len() / 16) as u32,
                u32::from(wide),
            )
        } != 0
        {
            return Err("integer attention execution".into());
        }
        Ok(v.into_iter().map(i64::from).collect())
    }
}

pub(super) fn replay(y: &[Vec<i64>], gq: &[i64], gk: &[i64], trig: &[i64], exp: &[i64]) -> Result<Vec<i64>> {
    let mode = std::env::var("AKITA_ATTN").unwrap_or_else(|_| "stock".to_owned());
    if mode == "stock" {
        return attention(y, gq, gk, trig, exp);
    }
    let q = rotated(&norm(&concat_rows(&y[..2]), gq)?, trig, 16)?;
    let k = rotated(&norm(&y[2], gk)?, trig, 8)?;
    let v = y[3].as_chunks::<128>().0.iter().map(|x| x.map(|a| a as i32)).collect();
    let batch = QueryBatch::new(q, k, v, exp)?;
    let out = match mode.as_str() {
        "host" => batch.host(false),
        "host-wide" => batch.host(true),
        #[cfg(feature = "metal")]
        "metal" | "wide" => batch.metal(mode == "wide")?,
        "check" => {
            let expected = attention(y, gq, gk, trig, exp)?;
            if expected != batch.host(false) || expected != batch.host(true) {
                return Err("host attention mismatch".into());
            }
            #[cfg(feature = "metal")]
            if expected != batch.metal(false)? || expected != batch.metal(true)? {
                return Err("Metal attention mismatch".into());
            }
            expected
        }
        _ => return Err("unsupported AKITA_ATTN or missing Metal feature".into()),
    };
    if out.iter().any(|x| !(-(1 << 23)..(1 << 23)).contains(x)) {
        return Err("attention output outside 24 bits".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn large_and_tied() {
        // First KV head ties for all three keys. Its numerator passes
        // 2^31. The second head spans the two extreme signed 24-bit values.
        let a = 1 << 23;
        let mut q = vec![[1; 128]; 48];
        let mut k = vec![[0; 128]; 24];
        let mut v = vec![[-a; 128]; 24];
        let mut exp = vec![0; 4096];
        exp[0] = 127;
        exp[62] = 1;
        for t in 0..3 {
            q[16 * t + 2] = [-a; 128];
            k[8 * t + 1] = [if t == 0 { -a } else { a - 1 }; 128];
            if t != 0 {
                v[8 * t + 1] = [a - 1; 128];
            }
        }
        // The third group's last query sees weights 127,1,0.
        k[10][0] = -(62 << 20) / 16;
        k[18][0] = -(63 << 20) / 16;
        q[36][0] = 16;
        v[10] = [a - 1; 128];
        let b = QueryBatch::new(q, k, v, &exp).unwrap();
        assert_eq!((b.narrow[32], b.narrow[34], b.narrow[36]), (1, 0, 1));
        let exact = b.host(true);
        assert_eq!(exact, b.host(false));
        assert_eq!(exact[32 * 128], -i64::from(a));
        assert_eq!(exact[34 * 128], -i64::from(a));
        assert_eq!(exact[36 * 128], -i64::from(a) + 131072);
        #[cfg(feature = "metal")]
        if std::env::var_os("AKITA_TEST_DEVICE").is_some() {
            assert_eq!(exact, b.metal(false).unwrap());
            assert_eq!(exact, b.metal(true).unwrap());
        }
    }
}
