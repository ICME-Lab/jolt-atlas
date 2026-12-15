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
// I0185. The omitted high part is a public shift in quotient units.
// For every escaped gap, the retained quotient lies on the zero tail.
pub(super) fn gap_words(g: i64, enabled: bool) -> Result<(u32, u32)> {
    if let Ok(word) = u32::try_from(g) {
        return Ok((word, 0));
    }
    if !enabled || !(1i64 << 32..1i64 << 33).contains(&g) {
        return Err("attention gap outside witness bounds".into());
    }
    let delta = if g < 3i64 << 31 { 32768 } else { 65536 };
    Ok(((g - (i64::from(delta) << 16)) as u32, delta))
}

#[cfg(feature = "metal")]
pub(super) struct Records {
    pub(super) shifts: Vec<(usize, u32)>,
    pub(super) gaps: Vec<u32>,
    pub(super) slacks: Vec<u32>,
    pub(super) winners: Vec<u32>,
    pub(super) carries: Vec<(usize, [u8; 256])>,
}

#[cfg(feature = "metal")]
impl Records {
    fn unpack(&mut self, batch: &QueryBatch, height: usize, enabled: bool) -> Result<()> {
        for (q, p) in self.winners.iter_mut().enumerate() {
            let escape = *p & (1 << 30) != 0;
            *p &= !(1 << 30);
            if *p >> 31 != 0 {
                let z = (*p & 0x7fff_ffff) >> 10;
                if z <= 32768 || z > 127 * (q as u32 / 16 + 1) {
                    return Err("attention denominator outside prefix".into());
                }
                *p &= 1023;
                let mut row = [0u8; 256];
                for (c, word) in self.slacks[q * 128..][..128].iter_mut().enumerate() {
                    let a = *word;
                    let b = (2 * z - 1).checked_sub(a).ok_or("bad full slack")?;
                    row[c] = (a >> 16) as u8;
                    row[128 + c] = (b >> 16) as u8;
                    *word = (a & 65535) | (b << 16);
                }
                if row.iter().any(|&e| e != 0) {
                    self.carries.push((q, row));
                }
            }
            // The unmarked prefix length is the invalid gap sentinel.
            if *p as usize > q / 16 {
                return Err("attention gap, slack or winner outside witness bounds".into());
            }
            if escape {
                if !enabled {
                    return Err("attention gap exceeds 32 bits".into());
                }
                let (i, h) = (q / 16, q % 16);
                let high = i >= height / 2;
                let r = if high { height - 1 - i } else { i };
                let dot = |j: usize| {
                    batch.q[q]
                        .iter()
                        .zip(&batch.k[j * 8 + h / 2])
                        .map(|(&a, &b)| i64::from(a) * i64::from(b))
                        .sum::<i64>()
                };
                let top = dot(*p as usize);
                let count = self.shifts.len();
                for j in 0..i + usize::from(!high) {
                    let s = if high { height - 1 - j } else { j };
                    let k = (h * (height / 2) + r) * height + s;
                    if self.gaps[k] != u32::MAX {
                        continue;
                    }
                    let source = if high && j == *p as usize { i } else { j };
                    let (lo, delta) = gap_words(top - dot(source), true)?;
                    self.gaps[k] = lo;
                    if delta != 0 {
                        self.shifts.push((k, delta));
                    }
                }
                if count == self.shifts.len() {
                    return Err("missing escaped gap".into());
                }
            }
        }
        self.shifts.sort_unstable();
        Ok(())
    }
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
        Ok(self.dispatch(wide, 0)?.0)
    }

    #[cfg(feature = "metal")]
    pub(super) fn dispatch(&self, wide: bool, height: usize) -> Result<(Vec<i64>, Records)> {
        self.capture(wide, height, false)
    }

    #[cfg(feature = "metal")]
    pub(super) fn capture(&self, wide: bool, height: usize, enabled: bool) -> Result<(Vec<i64>, Records)> {
        if height != 0 && (height < self.q.len() / 16 || height > 1024 || height % 2 != 0) {
            return Err("invalid attention height".into());
        }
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
                height: u32,
                gaps: *mut u32,
                slacks: *mut u32,
                winners: *mut u32,
            ) -> i32;
        }
        let code = include_bytes!("attention.metal");
        let mut v = vec![i32::MIN; 128 * self.q.len()];
        let mut records = Records {
            shifts: vec![],
            gaps: vec![0; 8 * height * height],
            slacks: vec![0; if height == 0 { 0 } else { v.len() }],
            winners: vec![0; if height == 0 { 0 } else { self.q.len() }],
            carries: vec![],
        };
        // SAFETY: The synchronous bridge writes one output and optional
        // slack per channel, one winner per query and 8*T*T packed gaps.
        // With zero height the three optional buffers are never accessed.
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
                height as u32,
                records.gaps.as_mut_ptr(),
                records.slacks.as_mut_ptr(),
                records.winners.as_mut_ptr(),
            )
        } != 0
        {
            return Err("integer attention execution".into());
        }
        records.unpack(self, height, enabled)?;
        Ok((v.into_iter().map(i64::from).collect(), records))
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
    fn gap_edges() -> Result<()> {
        for g in [
            0,
            1,
            (1i64 << 32) - 1,
            1i64 << 32,
            (3i64 << 31) - 1,
            3i64 << 31,
            (1i64 << 33) - 1,
        ] {
            let (word, shift) = gap_words(g, true)?;
            assert_eq!(g, i64::from(word) + (i64::from(shift) << 16));
            assert_eq!(gap_words(g, false).is_ok(), shift == 0);
            assert!(shift == 0 || word >= 1 << 31);
        }
        assert!(gap_words(-1, true).is_err());
        assert!(gap_words(1i64 << 33, true).is_err());
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn escaped_gaps() -> Result<()> {
        if std::env::var_os("AKITA_TEST_DEVICE").is_none() {
            return Ok(());
        }
        // Simultaneous exact u32 end point and overflow in a reflected
        // row, including the winner moved to the omitted diagonal.
        let mut exp = vec![0; 4096];
        exp[0] = 127;
        let mut q = vec![[0; 128]; 64];
        let mut k = vec![[0; 128]; 32];
        for i in [1, 3] {
            q[16 * i][0] = 1 << 21;
            q[16 * i][1] = 1;
        }
        k[8][0] = -2048;
        k[16][0] = -2048;
        k[16][1] = 1;
        k[24][0] = -3072;
        let mut b = QueryBatch::new(q, k, vec![[0; 128]; 32], &exp)?;
        for wide in [false, true] {
            let (_, w) = b.capture(wide, 4, true)?;
            assert_eq!(w.shifts, [(2, 32768), (3, 65536), (5, 32768)]);
            assert_eq!(w.gaps[1], u32::MAX);
            assert_eq!([w.gaps[2], w.gaps[3], w.gaps[5]], [1 << 31; 3]);
            assert!(b.dispatch(wide, 4).is_err());
        }
        b.k[24][0] = -4096;
        assert!(b.capture(false, 4, true).is_err());
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn wide_slacks() -> Result<()> {
        if std::env::var_os("AKITA_TEST_DEVICE").is_none() {
            return Ok(());
        }
        let t = 1024;
        let batch = QueryBatch::new(
            vec![[0; 128]; 16 * t],
            vec![[0; 128]; 8 * t],
            vec![[0; 128]; 8 * t],
            &[127; 4096],
        )?;
        let (out, mut records) = batch.dispatch(false, t)?;
        assert!(out.iter().all(|&x| x == 0));
        assert!(records.gaps.iter().all(|&x| x == 0));
        assert!(records.winners.iter().all(|&x| x == 0));
        let mut rows = records.carries.iter();
        for (q, row) in records.slacks.chunks_exact(128).enumerate() {
            let z = 127 * (q as u32 / 16 + 1);
            assert!(row.iter().all(|&p| p == ((z & 65535) | ((z - 1) << 16))));
            if z >= 65536 {
                let (key, hi) = rows.next().ok_or("missing carries")?;
                assert_eq!(*key, q);
                assert!(hi[..128].iter().all(|&x| x == (z >> 16) as u8));
                assert!(hi[128..].iter().all(|&x| x == ((z - 1) >> 16) as u8));
            }
        }
        assert!(rows.next().is_none());
        for word in [1, 0x8000_0000, 0x9000_0000] {
            records.winners[0] = word;
            assert!(records.unpack(&batch, t, true).is_err());
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn packed_forward() -> Result<()> {
        if std::env::var_os("AKITA_TEST_DEVICE").is_none() {
            return Ok(());
        }
        // A partial rectangle and an exact one. Test first winners,
        // the high-row swap, both halves of a SIMD boundary and
        // negative outputs against an independent wide host replay.
        for (t, rows) in [(64usize, 26usize), (64, 64), (256, 197)] {
            let q = (0..16 * rows)
                .map(|j| {
                    let mut x = [0; 128];
                    x[0] = match j % 4 {
                        0 => 0,
                        1 => 1 << 19,
                        2 => -(1 << 20),
                        _ => 1 << 20,
                    };
                    x
                })
                .collect();
            let k = (0..8 * rows)
                .map(|j| {
                    let mut x = [0; 128];
                    let row = j / 8;
                    x[0] = if row == 2 || row == 132 {
                        55
                    } else {
                        ((row * 7) % 13) as i32 - 6
                    };
                    x
                })
                .collect();
            let v = (0..8 * rows)
                .map(|j| std::array::from_fn(|c| ((j * 13 + 37 * c) % 2001) as i32 - 1000))
                .collect();
            let exp = (0..4096).map(|i| (127 - i).max(0)).collect::<Vec<i64>>();
            let b = QueryBatch::new(q, k, v, &exp)?;
            let mut gaps = vec![0u32; 8 * t * t];
            let mut expected = vec![0; rows * 2048];
            let mut slacks = vec![0; rows * 2048];
            let mut winners = vec![0; rows * 16];
            for j in 0..rows * 16 {
                let (i, h) = (j / 16, j % 16);
                let row = &mut expected[128 * j..][..128];
                let den = b.products(j, true, &mut [0; 1024], row, |peak, scores| {
                    let p = scores.iter().position(|&v| v == peak).unwrap();
                    winners[j] = p as u32;
                    // Enumerate actual keys instead of destination slots.
                    for (key, &s) in scores.iter().enumerate() {
                        if i >= t / 2 && key == p {
                            continue;
                        }
                        let (r, c) = if i < t / 2 {
                            (i, key)
                        } else {
                            (t - 1 - i, t - 1 - if key == i { p } else { key })
                        };
                        gaps[(h * t / 2 + r) * t + c] = (peak - s) as u32;
                    }
                });
                for (c, v) in row.iter_mut().enumerate() {
                    let a = 2 * *v + den;
                    *v = a.div_euclid(2 * den);
                    let lo = a.rem_euclid(2 * den);
                    slacks[j * 128 + c] = (lo + 65536 * (2 * den - 1 - lo)) as u32;
                }
            }
            for wide in [false, true] {
                let (out, data) = b.dispatch(wide, t)?;
                assert_eq!(out, expected);
                assert_eq!(data.winners, winners);
                assert_eq!(data.slacks, slacks);
                assert_eq!(data.gaps, gaps);
            }
        }
        // Only the gap overflows. The valid maximum gap must survive intact.
        let mut exp = vec![0; 4096];
        exp[0] = 127;
        let mut q = vec![[0; 128]; 32];
        q[16][0] = 1 << 21;
        q[16][1] = 1;
        let mut k = vec![[0; 128]; 16];
        k[8][0] = 2048;
        k[8][1] = -1;
        let mut b = QueryBatch::new(q, k, vec![[0; 128]; 16], &exp)?;
        let (_, p) = b.dispatch(false, 2)?;
        assert_eq!(p.gaps[1], u32::MAX);
        b.k[8][1] = 0;
        assert!(b.dispatch(false, 2).is_err());
        // Equal zero scores make H=127*517, above the 16-bit bound.
        let rows = 517;
        let b = QueryBatch::new(
            vec![[0; 128]; 16 * rows],
            vec![[0; 128]; 8 * rows],
            vec![[0; 128]; 8 * rows],
            &exp,
        )?;
        let (_, w) = b.dispatch(false, 1024)?;
        assert_eq!(w.carries.len(), 16);
        assert_eq!(w.carries[0], (516 * 16, [1; 256]));
        assert_eq!(w.slacks[516 * 16 * 128], 123 | (122 << 16));
        Ok(())
    }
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
