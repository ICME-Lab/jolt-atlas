//! Numeric D terms before the column challenges. After the tenth
//! challenge the original per-plane equations always take over.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Stock,
    Project,
    Metal,
    Direct,
    Check,
}
impl Mode {
    pub(super) fn read(enabled: bool) -> Result<Self> {
        if !enabled {
            return Ok(Self::Stock);
        }
        let v = match std::env::var("AKITA_LOW").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("stock") => Self::Stock,
            Ok("project") => Self::Project,
            Ok("metal") => Self::Metal,
            Ok("direct") => Self::Direct,
            Ok("check") => Self::Check,
            _ => return Err("invalid AKITA_LOW".into()),
        };
        if v.gpu() && !cfg!(feature = "metal") {
            return Err("low range grid requires Metal".into());
        }
        Ok(v)
    }
    pub(super) fn gpu(self) -> bool {
        matches!(self, Self::Metal | Self::Direct | Self::Check)
    }
}

// The linear and histogram terms use the same original three-bit words.
// Keep the actual signed column sum. Only the range term admits reflection.
pub(super) fn prefix(raw: &[Pack], z: &Table, planes: &[E]) -> Option<(Prefix, Vec<E>)> {
    if z.offsets.iter().any(|&x| x != E::zero()) {
        return None;
    }
    let mut s = vec![E::zero(); K];
    let mut mass = vec![E::zero(); 2048];
    let suffix = sc::equality(&z.tau[2..10]);
    for (u, row) in raw.as_chunks::<{ K / 8 }>().0.iter().enumerate() {
        if z.quad[u] != E::zero() && row.iter().any(|p| p.words() != [4 * 585; 2]) {
            return None;
        }
        let a = z.lo[u];
        let b = a + a;
        let c = b + a;
        let digits = [-(b + b), -c, -b, -a, E::zero(), a, b, c];
        for (i, key) in row.iter().flat_map(|p| p.words()).enumerate() {
            mass[key.min(4095 - key)] += planes[u] * suffix[i];
            for j in 0..4 {
                s[4 * i + j] += digits[(key >> (3 * j)) & 7];
            }
        }
    }
    let mut lane = [E::zero(); 4];
    let mut reads = [E::zero(); 4];
    for (i, q) in z.a.as_chunks::<4>().0.iter().enumerate() {
        let tail = q.iter().copied().fold(E::zero(), |x, y| x + y);
        for j in 0..4 {
            reads[j] += tail * s[4 * i + j];
            lane[j] += q[j];
        }
    }
    let mut matrix = reads.map(|v| lane.map(|x| v * x));
    for &(k, c) in &z.sparse {
        for (j, row) in matrix.iter_mut().enumerate() {
            let d = Pack::digits(raw[k / 8].words()[(k / 4) & 1])[j];
            row[k % 4] += c * ext(scalar(i64::from(d)));
        }
    }
    Some((Prefix { matrix, mass }, s))
}

pub(super) fn numeric(s: &[E], column: &[E]) -> [E; 3] {
    debug_assert_eq!(s.len(), column.len());
    let mut m = [E::zero(); 3];
    for (&[x, y], &[a, b]) in s.as_chunks::<2>().0.iter().zip(column.as_chunks::<2>().0) {
        m[0] += x * a;
        m[1] += y * b;
        m[2] += (y - x) * (b - a);
    }
    m
}

#[cfg(feature = "metal")]
pub(super) fn range(d: &DigitFold<'_>, z: &Table, reader: &Reader, j: usize, grouped: bool) -> Result<[E; 9]> {
    extern "C" {
        fn digit_grid(
            code: *const u8,
            len: usize,
            raw: *const u8,
            table: *const u64,
            words: usize,
            weights: *const u64,
            tau: *const u64,
            out: *mut u64,
            j: u32,
            depth: u32,
            grouped: u32,
        ) -> i32;
    }
    let raw = d.raw.as_ptr().cast::<u8>();
    if !(2..10).contains(&j) || !raw.addr().is_multiple_of(16384) || std::mem::size_of_val(d.raw) != 6 << 20 {
        return Err("digit grid extent".into());
    }
    let pack = |x: &E| x.coeffs.map(|v| v.to_canonical_u64());
    let v = if j < reader.depth { &reader.lut } else { &d.data };
    let table = v.iter().map(pack).collect::<Vec<_>>();
    let tau = z.tau.iter().map(pack).collect::<Vec<_>>();
    let mut weights = d.planes.iter().map(pack).collect::<Vec<_>>();
    weights.resize(PLANES + 256, [0u64; 2]);
    let suffix = sc::equality(&z.tau[j + 1..10]);
    for (dst, x) in weights[PLANES + suffix.len()..].iter_mut().zip(suffix.iter()) {
        *dst = pack(x);
    }
    let mut out = [[0u64; 2]; 9];
    let source = concat!(
        include_str!("projection.metal"),
        "\n",
        include_str!("range.metal"),
        "\n",
        include_str!("moments.metal")
    );
    // Rust owns the aligned packed input and the canonical coordinates
    // until completion of this synchronous command.
    let rc = unsafe {
        digit_grid(
            source.as_ptr(),
            source.len(),
            raw,
            table.as_ptr().cast(),
            table.len(),
            weights.as_ptr().cast(),
            tau.as_ptr().cast(),
            out.as_mut_ptr().cast(),
            j as u32,
            reader.depth as u32,
            u32::from(grouped && j == 2 && reader.depth > 2),
        )
    };
    if rc != 0 || out.iter().flatten().any(|&x| x >= u64::MAX - 58) {
        return Err("Metal digit grid".into());
    }
    Ok(out.map(|[a, b]| E::new(F::from_u64(a), F::from_u64(b))))
}
