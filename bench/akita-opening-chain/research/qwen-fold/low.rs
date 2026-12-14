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

// Tau[2..18] is the entire weight inside a gate lane. A digit slab
// has 64 such blocks with different tau[18..24] weights.
pub(super) struct Bins {
    pub(super) inner: Vec<E>,
    outer: Vec<E>,
    wide: bool,
}

pub(super) fn bins(tau: &[E], paired: bool) -> Result<(bool, Option<Bins>)> {
    if !paired {
        return Ok((false, None));
    }
    match std::env::var("AKITA_BINS").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("stock") => Ok((false, None)),
        Ok("parallel") => Ok((true, None)),
        Ok(v @ ("split" | "wide")) => Ok((
            true,
            Some(Bins {
                inner: sc::equality(&tau[2..18]),
                outer: sc::equality(&tau[18..]),
                wide: v == "wide",
            }),
        )),
        _ => Err("invalid AKITA_BINS".into()),
    }
}

fn multiples(a: E) -> [E; 8] {
    let b = a + a;
    let c = b + a;
    [-(b + b), -c, -b, -a, E::zero(), a, b, c]
}

pub(super) fn reduce(n: u128) -> F {
    // A full column has at most 2^14 canonical summands.
    debug_assert!(n < 1u128 << 80);
    let p = (1u128 << 64) - 59;
    let x = u128::from(n as u64) + 59 * (n >> 64);
    F::from_u64(if x < p { x as u64 } else { (x - p) as u64 })
}

fn split<const WIDE: bool>(raw: &[Pack], z: &Table, bins: &Bins, mass: &mut [E], s: &mut [E]) -> Option<()> {
    let mut wide = if WIDE { vec![[0u128; 2]; K] } else { vec![] };
    let mut local = vec![E::zero(); 2048];
    for (b, block) in raw.as_chunks::<{ 1 << 15 }>().0.iter().enumerate() {
        local.fill(E::zero());
        for (u, row) in block.as_chunks::<{ K / 8 }>().0.iter().enumerate() {
            let plane = 256 * b + u;
            if z.quad[plane] != E::zero() && row.iter().any(|p| p.words() != [4 * 585; 2]) {
                return None;
            }
            let digits = multiples(z.lo[plane]);
            let wide_digits = if WIDE {
                digits.map(|v| v.coeffs.map(|f| f.to_canonical_u64()))
            } else {
                [[0; 2]; 8]
            };
            for (i, key) in row.iter().flat_map(|p| p.words()).enumerate() {
                local[key.min(4095 - key)] += bins.inner[256 * u + i];
                for j in 0..4 {
                    let code = (key >> (3 * j)) & 7;
                    if WIDE {
                        let x = wide_digits[code];
                        wide[4 * i + j][0] += u128::from(x[0]);
                        wide[4 * i + j][1] += u128::from(x[1]);
                    } else {
                        s[4 * i + j] += digits[code];
                    }
                }
            }
        }
        for (m, &h) in mass.iter_mut().zip(&local) {
            *m += bins.outer[b] * h;
        }
    }
    if WIDE {
        for (y, [a, b]) in s.iter_mut().zip(wide) {
            *y = E::new(reduce(a), reduce(b));
        }
    }
    Some(())
}

// The linear and histogram terms use the same original three-bit words.
// Keep the actual signed column sum. Only the range term admits reflection.
pub(super) fn prefix(raw: &[Pack], z: &Table, planes: &[E], bins: Option<&Bins>) -> Option<(Prefix, Vec<E>)> {
    if z.offsets.iter().any(|&x| x != E::zero()) {
        return None;
    }
    let mut s = vec![E::zero(); K];
    let mut mass = vec![E::zero(); 2048];
    if let Some(bins) = bins {
        if bins.wide {
            split::<true>(raw, z, bins, &mut mass, &mut s)?
        } else {
            split::<false>(raw, z, bins, &mut mass, &mut s)?
        }
    } else {
        let suffix = sc::equality(&z.tau[2..10]);
        for (u, row) in raw.as_chunks::<{ K / 8 }>().0.iter().enumerate() {
            if z.quad[u] != E::zero() && row.iter().any(|p| p.words() != [4 * 585; 2]) {
                return None;
            }
            let digits = multiples(z.lo[u]);
            for (i, key) in row.iter().flat_map(|p| p.words()).enumerate() {
                mass[key.min(4095 - key)] += planes[u] * suffix[i];
                for j in 0..4 {
                    s[4 * i + j] += digits[(key >> (3 * j)) & 7];
                }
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
    let (enabled, check) = super::rational::mode(false)?;
    let active = enabled && j == 2 && reader.depth > 2;
    let actual = range_impl(d, z, reader, j, grouped, active)?;
    if active && check && actual[..8] != range_impl(d, z, reader, j, grouped, false)?[..8] {
        return Err("D rational interpolation disagreement".into());
    }
    Ok(actual)
}
#[cfg(feature = "metal")]
fn range_impl(
    d: &DigitFold<'_>,
    z: &Table,
    reader: &Reader,
    j: usize,
    grouped: bool,
    rational: bool,
) -> Result<[E; 9]> {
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
        include_str!("rational.metal"),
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
            if rational {
                2
            } else {
                u32::from(grouped && j == 2 && reader.depth > 2)
            },
        )
    };
    if rc != 0 || out.iter().flatten().any(|&x| x >= u64::MAX - 58) {
        return Err("Metal digit grid".into());
    }
    let m = out.map(|[a, b]| E::new(F::from_u64(a), F::from_u64(b)));
    Ok(if rational {
        super::rational::interpolate(&m, z.tau[j] == E::zero())
    } else {
        m
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_sum() {
        let p = (1u128 << 64) - 59;
        for n in [
            0,
            1,
            p - 1,
            p,
            2 * p,
            (1u128 << 64) - 1,
            1u128 << 64,
            (p - 1) * 16384,
            (1u128 << 80) - 1,
        ] {
            assert_eq!(reduce(n).to_canonical_u64(), (n % p) as u64);
        }
    }

    #[test]
    fn suffix_order() {
        for salt in [0i64, 1, 197] {
            let tau: Vec<E> = (0..24)
                .map(|i| E::new(scalar(salt + i), scalar(i * salt)))
                .collect();
            let plane = sc::equality(&tau[10..]);
            let low = sc::equality(&tau[2..10]);
            let inner = sc::equality(&tau[2..18]);
            let outer = sc::equality(&tau[18..]);
            for (b, &x) in outer.iter().enumerate() {
                for (i, &y) in inner.iter().enumerate() {
                    assert_eq!(plane[256 * b + i / 256] * low[i % 256], x * y);
                }
            }
        }
    }
}
