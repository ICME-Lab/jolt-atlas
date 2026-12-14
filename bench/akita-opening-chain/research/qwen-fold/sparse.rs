//! Optional GPU operations in the upstream decompose-fold dispatch.
//! The upstream prover owns the sampler, retry checks and complete transcript.
use super::*;

#[derive(PartialEq, Eq, Copy, Clone)]
enum Kernel {
    Stock,
    Packed,
    Direct,
    Window,
    Short,
    Check,
    Bench,
}
pub(super) struct State {
    kernel: Kernel,
    calls: AtomicUsize,
    expected: usize,
    seen: AtomicUsize,
}
impl State {
    pub(super) fn new(available: bool, expected: usize) -> R<Self> {
        let name = if expected == 0 {
            "AKITA_WEIGHT_FOLD"
        } else {
            "AKITA_DIGIT_FOLD"
        };
        let kernel = match std::env::var(name).as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("stock") => Kernel::Stock,
            Ok("direct") => Kernel::Direct,
            Ok("window") if expected == 0 => Kernel::Window,
            Ok("short") if expected == 0 => Kernel::Short,
            Ok("tile") if expected != 0 => Kernel::Short,
            Ok("packed") if expected != 0 => Kernel::Packed,
            Ok("check") => Kernel::Check,
            Ok("bench") => Kernel::Bench,
            _ => return Err(bad(&format!("invalid {name}"))),
        };
        if kernel != Kernel::Stock && !available {
            return Err(bad("GPU Fold needs resident columns"));
        }
        Ok(Self {
            kernel,
            expected,
            seen: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
        })
    }
    pub(super) fn finish(&self) -> R<()> {
        let n = self.calls.swap(0, Ordering::Relaxed);
        if self.kernel != Kernel::Stock {
            let kind = if self.expected == 0 { "weight" } else { "digit" };
            if n == 0 || self.seen.swap(0, Ordering::Relaxed) != self.expected {
                return Err(bad("missing GPU Fold"));
            }
            eprintln!("GPU {kind} Fold calls {n} stock comparison {}", self.compare());
        }
        Ok(())
    }
    pub(super) fn compare(&self) -> bool {
        matches!(self.kernel, Kernel::Check | Kernel::Bench)
    }
    pub(super) fn enabled(&self) -> bool {
        self.kernel != Kernel::Stock
    }
}

fn offsets(cs: &[akita_challenges::SparseChallenge]) -> R<Vec<u16>> {
    let mut offsets = Vec::with_capacity(cs.len() * 31);
    for c in cs {
        c.validate::<2048>()?;
        if c.positions.len() != 31 {
            return Err(bad("unexpected sparse weight"));
        }
        for (&shift, &sign) in c.positions.iter().zip(&c.coeffs) {
            if !shift.is_multiple_of(16) || !matches!(sign, -1 | 1) {
                return Err(bad("unexpected sparse term"));
            }
            let start = if sign < 0 { 1024 } else { 512 };
            offsets.push(start - (shift / 4) as u16);
        }
    }
    Ok(offsets)
}

pub(super) fn run<const D: usize>(src: &Batch<'_>, plan: DecomposeFoldBatchPlan<'_>) -> R<CpuFoldResponses> {
    extern "C" {
        fn fold_weights(
            code: *const u8,
            len: usize,
            matrices: *const *const i16,
            offsets: *const u16,
            out: *mut i32,
            mode: u32,
        ) -> i32;
    }
    let state = &src.0[0].cache.sparse;
    let mode = match state.kernel {
        Kernel::Stock | Kernel::Packed => return Err(bad("unexpected GPU dispatch")),
        Kernel::Direct => 0,
        Kernel::Window => 1,
        Kernel::Short | Kernel::Check => 2,
        Kernel::Bench => 3,
    };
    let DecomposeFoldBatchPlan::Sparse {
        challenges,
        num_positions_per_block: 1024,
        num_digits: 1,
        log_basis,
    } = plan
    else {
        return Err(bad("unexpected GPU fold plan"));
    };
    if D != 2048
        || !(12..=16).contains(&log_basis)
        || src.0.len() != columns::NW
        || plan.validate_uniform_batch(src.0.iter().map(|_| 8))? != 8
        || challenges.len() != columns::NW * 8
    {
        return Err(bad("unexpected weight geometry"));
    }
    let mut maximum = 0;
    let mut matrices = Vec::with_capacity(columns::NW);
    for (k, s) in src.0.iter().enumerate() {
        if k != s.i || s.base.is_some() || !Arc::ptr_eq(&s.cache, &src.0[0].cache) {
            return Err(bad("unexpected weight buffer order"));
        }
        let g = s.shared();
        if g.slice().len() != columns::extent(k) {
            return Err(bad("unexpected column extent"));
        }
        maximum = maximum.max(g.bound);
        matrices.push(g.slice().as_ptr());
    }
    // F0378 for every subset of the eight independent challenge supports.
    if mode >= 2 && maximum > 32767 {
        return Err(bad("16-bit Fold certificate exceeded"));
    }
    let offsets = offsets(challenges)?;
    let code = include_bytes!("sparse.metal");
    let mut out = vec![0i32; 1024 * D];
    // The page-aligned, immutable inputs are borrowed until the synchronous
    // command has completed. All buffer extents and indices were checked above.
    let rc = unsafe {
        fold_weights(
            code.as_ptr(),
            code.len(),
            matrices.as_ptr(),
            offsets.as_ptr(),
            out.as_mut_ptr(),
            mode,
        )
    };
    if rc != 0 {
        return Err(bad("Metal sparse weight Fold"));
    }
    eprintln!(
        "weight Fold 36 columns basis {log_basis} bound {maximum} shifts {} coefficients {}",
        offsets.len(),
        out.len()
    );
    state.calls.fetch_add(1, Ordering::Relaxed);
    Ok(CpuFoldResponses::sparse(
        DecomposeFoldWitness::from_centered_flat::<D>(out)?,
    ))
}

// The host verifies the multiplicities before exposing unsigned byte
// indices to the kernel. The D=64 subring can include doubled shifts.
fn digit_offsets<const D: usize>(cs: &[akita_challenges::SparseChallenge], h: u32) -> R<(Vec<u8>, usize)> {
    let s = D as u32 / h;
    let terms = cs
        .first()
        .ok_or_else(|| bad("missing digit challenge"))?
        .positions
        .len();
    if !matches!((s, terms), (64, 41 | 42) | (128, 31)) {
        return Err(bad(&format!("digit challenge S={s}, terms={terms}")));
    }
    let mut result = Vec::with_capacity(cs.len() * terms);
    for c in cs {
        c.validate::<D>()?;
        if c.positions.len() != terms {
            return Err(bad("uneven digit support"));
        }
        let start = result.len();
        for m in [1, 2] {
            for (&shift, &v) in c.positions.iter().zip(&c.coeffs) {
                if v.unsigned_abs() != m {
                    continue;
                }
                if !shift.is_multiple_of(h) {
                    return Err(bad("outside digit subring"));
                }
                let offset = (if v < 0 { s } else { 2 * s }) - shift / h;
                result.push((offset % (2 * s)) as u8);
            }
            if result.len() - start != if m == 1 { 31 } else { terms } {
                return Err(bad("unexpected digit challenge mass"));
            }
        }
    }
    Ok((result, terms))
}
pub(super) fn digits<const D: usize>(src: &Batch<'_>, plan: DecomposeFoldBatchPlan<'_>) -> R<CpuFoldResponses> {
    extern "C" {
        fn fold_digits(
            code: *const u8,
            len: usize,
            slabs: *const *const u8,
            offsets: *const u8,
            out: *mut i32,
            shape: u32,
            width: u32,
            terms: u32,
            mode: u32,
        ) -> i32;
    }
    let first = src.0[0];
    let state = &first.cache.packed;
    let mode = match state.kernel {
        Kernel::Direct => 0,
        Kernel::Short | Kernel::Check => 1,
        Kernel::Packed => 2,
        Kernel::Bench => 3,
        _ => return Err(bad("unexpected digit path")),
    };
    let DecomposeFoldBatchPlan::Sparse {
        challenges,
        num_positions_per_block: positions,
        num_digits: 1,
        log_basis,
    } = plan
    else {
        return Err(bad("expected single packed digits"));
    };
    let (shape, h, width) = match (first.cache.slots.len(), first.i, D, positions) {
        (n, columns::NW, 1024, 2048) if columns::long() && matches!(n - columns::NW, 12 | 48) => {
            (6, 16, n - columns::NW)
        }
        (n, columns::NW, 1024, 4096) if columns::long() && matches!(n - columns::NW, 188 | 198 | 246 | 270) => {
            (7, 16, n - columns::NW)
        }
        (columns::SINGLE, columns::NW, 1024, 1024) => (0, 16, 7),
        (columns::TWO, columns::NW, 1024, 1024) => (1, 8, 7),
        (columns::TWO, columns::SINGLE, 256, 4096) => (2, 2, 7),
        (columns::SIX, columns::NW, 1024, 1024) => (0, 16, 6),
        (columns::DUO, columns::NW, 1024, 1024) => (1, 8, 6),
        (columns::DUO, columns::SIX, 512, 2048) => (3, 4, 6),
        (columns::SIX, columns::NW, 256, 2048) | (columns::DUO, columns::SIX, 256, 2048) => (4, 2, 6),
        (columns::DUO, columns::NW, 1024, 512) => (5, 8, 6),
        (columns::SIX, columns::NW, 512, 2048) => (3, 4, 6),
        (columns::DUO, columns::SIX, 1024, 1024) => (1, 8, 6),
        _ => return Err(bad("unknown digit shape")),
    };
    let blocks = (1 << 24) / (D * positions);
    if !(3..=16).contains(&log_basis)
        || src.0.len() != width
        || plan.validate_uniform_batch(src.0.iter().map(|_| blocks))? != blocks
        || challenges.len() != width * blocks
    {
        return Err(bad("unexpected digit batch"));
    }
    let mut slabs = Vec::with_capacity(width);
    for (k, s) in src.0.iter().enumerate() {
        if s.i != first.i + k || !Arc::ptr_eq(&first.cache, &s.cache) || s.base.is_none() {
            return Err(bad("unexpected digit buffer order"));
        }
        let slab = s
            .slab
            .as_ref()
            .ok_or_else(|| bad("missing packed digit source"))?;
        let addr = slab.as_ptr().cast::<u8>();
        if !addr.addr().is_multiple_of(16384) || std::mem::size_of_val(&slab[..]) != 6 << 20 {
            return Err(bad("unshared digit extent"));
        }
        slabs.push(addr);
    }
    let (off, terms) = digit_offsets::<D>(challenges, h)?;
    let mut out = vec![0i32; D * positions];
    let code = include_bytes!("sparse.metal");
    // The original Arc<Slab> owners remain live until the synchronous
    // command completes. F0472 justifies adding the unpacked groups of up to six
    // in i32. The output length is determined by the pinned position count.
    let rc = unsafe {
        fold_digits(
            code.as_ptr(),
            code.len(),
            slabs.as_ptr(),
            off.as_ptr(),
            out.as_mut_ptr(),
            shape,
            width as u32,
            terms as u32,
            mode,
        )
    };
    if rc != 0 {
        return Err(bad("Metal digit response"));
    }
    state.calls.fetch_add(1, Ordering::Relaxed);
    state
        .seen
        .fetch_or(if first.i == columns::NW { 1 } else { 2 }, Ordering::Relaxed);
    eprintln!(
        "digit Fold shape {shape} basis {log_basis} terms {terms} bound {} coefficients {}",
        width * blocks * 4 * (31 + 2 * (terms - 31)),
        out.len()
    );
    Ok(CpuFoldResponses::sparse(
        DecomposeFoldWitness::from_centered_flat::<D>(out)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::{digit_offsets, offsets};
    use akita_challenges::SparseChallenge;
    #[test]
    fn shape_guard() {
        let c = SparseChallenge {
            positions: (0..30).map(|i| 16 * i).chain([2032]).collect(),
            coeffs: (0..31).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect(),
        };
        let good = offsets(std::slice::from_ref(&c)).unwrap();
        assert_eq!((good[0], good[1], good[30]), (512, 1020, 4));
        for i in 0..6 {
            let mut d = c.clone();
            match i {
                0 => d.positions[2] = 16,
                1 => d.positions[1] = 1,
                2 => d.positions[1] = 2048,
                3 => d.coeffs[1] = 2,
                4 => d.coeffs[1] = 0,
                _ => {
                    d.positions.pop();
                    d.coeffs.pop();
                }
            }
            assert!(offsets(&[d]).is_err());
        }
    }

    #[test]
    fn mixed_digit_signs() {
        let mut c = SparseChallenge {
            positions: (0..42).map(|x| 16 * x).collect(),
            coeffs: (0..42).map(|j| if j < 31 { 1 } else { -2 }).collect(),
        };
        c.positions[41] = 1008;
        for mass in [42, 41] {
            let (list, n) = digit_offsets::<1024>(std::slice::from_ref(&c), 16).unwrap();
            assert_eq!((n, list[0], list[1], list[31]), (mass, 0, 127, 33));
            if mass == 42 {
                assert_eq!(list[41], 1);
            }
            c.coeffs.pop();
            c.positions.pop();
        }
        assert!(digit_offsets::<1024>(std::slice::from_ref(&c), 16).is_err());
        c.positions.push(640);
        c.coeffs.push(1);
        assert!(digit_offsets::<1024>(std::slice::from_ref(&c), 16).is_err());
        c.coeffs[40] = -2;
        c.positions[40] = 641;
        assert!(digit_offsets::<1024>(std::slice::from_ref(&c), 16).is_err());
        c.coeffs.truncate(31);
        c.positions = (0..30).map(|x| 2 * x).chain([254]).collect();
        c.coeffs[30] = -1;
        let (v, _) = digit_offsets::<256>(std::slice::from_ref(&c), 2).unwrap();
        assert_eq!((v[0], v[1], v[30]), (0, 255, 1));
    }
}
