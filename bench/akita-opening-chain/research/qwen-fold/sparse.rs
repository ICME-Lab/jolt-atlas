//! One optional GPU operation in the upstream decompose-fold dispatch.
//! The upstream prover owns the sampler, retry checks and complete transcript.
use super::*;

#[derive(PartialEq, Eq, Copy, Clone)]
enum Kernel {
    Stock,
    Direct,
    Window,
    Short,
    Check,
    Bench,
}
pub(super) struct State {
    kernel: Kernel,
    calls: AtomicUsize,
}
impl State {
    pub(super) fn new(available: bool) -> R<Self> {
        let kernel = match std::env::var("AKITA_WEIGHT_FOLD").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("stock") => Kernel::Stock,
            Ok("direct") => Kernel::Direct,
            Ok("window") => Kernel::Window,
            Ok("short") => Kernel::Short,
            Ok("check") => Kernel::Check,
            Ok("bench") => Kernel::Bench,
            _ => return Err(bad("invalid AKITA_WEIGHT_FOLD")),
        };
        if kernel != Kernel::Stock && !available {
            return Err(bad("GPU weight Fold needs resident columns"));
        }
        Ok(Self {
            kernel,
            calls: AtomicUsize::new(0),
        })
    }
    pub(super) fn finish(&self) -> R<()> {
        let n = self.calls.swap(0, Ordering::Relaxed);
        if self.kernel != Kernel::Stock {
            if n == 0 {
                return Err(bad("missing GPU weight Fold"));
            }
            eprintln!("GPU weight Fold calls {n} stock comparison {}", self.compare());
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
        Kernel::Stock => return Err(bad("unexpected GPU dispatch")),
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
    // F378 for every subset of the eight independent challenge supports.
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

#[cfg(test)]
mod tests {
    use super::offsets;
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
}
