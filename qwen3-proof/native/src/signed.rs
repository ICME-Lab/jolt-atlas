//! Native signed source with accelerated full-tile opening callbacks.
//! The backend keeps ownership of the descriptor, digit and bound checks.
use super::{E, F};
use akita_cpu_backend::CpuBackend;
use akita_error::AkitaError;
use akita_pcs::custom_source::*;
use std::{
    borrow::Cow,
    sync::{Arc, OnceLock},
    time::Instant,
};

type R<T> = std::result::Result<T, AkitaError>;
type Part = SubringCoefficientPackingPartials<F>;
type Tiles<'a> = &'a [&'a [i16]];
pub struct Kernels {
    pub pack: fn(Tiles<'_>, usize, usize, &[E]) -> Vec<E>,
    pub fold: fn(Tiles<'_>, usize, usize, &[u32], usize) -> Vec<i32>,
    pub audit: bool,
}
static GPU: OnceLock<Kernels> = OnceLock::new();
pub fn install(kernels: Kernels) {
    assert!(GPU.set(kernels).is_ok())
}
pub(super) struct Source(pub usize, pub SignedBlockPoly, pub Arc<Vec<i16>>);
pub(super) struct Batch<'a>(&'a [&'a Source]);
impl<'a> Batch<'a> {
    fn tiles(&self) -> Vec<&'a [i16]> {
        self.0.iter().map(|s| s.2.as_slice()).collect()
    }
}
impl CommitmentSource<F> for Source {
    fn descriptor(&self) -> R<CommitSourceDescriptor> {
        CommitmentSource::<F>::descriptor(&self.1)
    }
    fn committed_centered_reach(&self, m: u128, t: u128) -> R<(u128, u128)> {
        CommitmentSource::<F>::committed_centered_reach(&self.1, m, t)
    }
    fn available_polynomial_types(&self, p: &CommitInnerPlan) -> R<AvailablePolynomialTypes> {
        CommitmentSource::<F>::available_polynomial_types(&self.1, p)
    }
    fn represent_as(
        &self,
        s: PolynomialTypeSelection,
        p: &CommitInnerPlan,
    ) -> R<PolynomialRepresentation<'_, F>> {
        self.1.represent_as(s, p)
    }
}
impl SourceCoefficients<F> for Source {
    fn source_coefficients(&self) -> R<Cow<'_, [F]>> {
        self.1.source_coefficients()
    }
}
impl RootPolyMeta<F> for Source {
    fn num_vars(&self) -> usize {
        self.1.num_vars()
    }
}
impl<const D: usize> RootPolyShape<F, D> for Source {
    fn num_ring_elems(&self) -> usize {
        self.1.len().div_ceil(D)
    }
}
impl<const D: usize> RootOpeningSource<F, D> for Source {
    type OpeningView<'a> = SignedBlocks<'a>;
    type OpeningBatchView<'a> = Batch<'a>;
    fn opening_view(&self) -> R<SignedBlocks<'_>> {
        Ok(self.1.blocks())
    }
    fn opening_batch<'a>(ps: &'a [&'a Self]) -> R<Batch<'a>> {
        assert!(!ps.is_empty());
        assert!(ps.iter().enumerate().all(|(j, p)| p.0 == j));
        Ok(Batch(ps))
    }
}
impl<'a> Batch<'a> {
    fn blocks(&self) -> Vec<SignedBlocks<'a>> {
        self.0.iter().map(|p| p.1.blocks()).collect()
    }
}

impl<const D: usize> SubringCoefficientPackingBatchKernel<Batch<'_>, F, E, D> for CpuBackend<F, E> {
    fn coefficient_packing_partials_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: Batch<'_>,
        plan: SubringCoefficientPackingPlan<'_, E>,
    ) -> R<Vec<Part>> {
        let stock = || {
            <Self as SubringCoefficientPackingBatchKernel<_,F,E,D>>::coefficient_packing_partials_batch(self,setup,src.blocks(),plan)
        };
        let Some(gpu) = GPU.get() else { return stock() };
        let time = Instant::now();
        let p = plan.tables.point();
        plan.validate::<D>(src.0[0].1.num_vars())?;
        let b = p.num_live_blocks();
        let pos = p.num_positions_per_block();
        if !src.0.iter().all(|x| x.1.len() == b * pos * D) {
            return stock();
        }
        let stride = p.geometry().subring_embedding_stride();
        let width = D / stride;
        let mut weights = Vec::with_capacity(pos * stride);
        for &z in plan.tables.position_weights() {
            weights.extend(plan.tables.packing_weights().iter().map(|&v| z * v))
        }
        assert_eq!(weights.len(), pos * stride);
        let values = (gpu.pack)(&src.tiles(), D, pos, &weights);
        assert_eq!(values.len(), b * src.0.len() * width);
        let out = values
            .chunks_exact(b * width)
            .map(|v| {
                let mut coords = Vec::with_capacity(2 * v.len());
                for row in v.chunks_exact(width) {
                    for k in 0..2 {
                        coords.extend(row.iter().map(|x| x.coeffs[k]))
                    }
                }
                Part::new(p.geometry(), b, coords)
            })
            .collect::<R<Vec<_>>>()?;
        let elapsed = time.elapsed().as_secs_f64();
        if gpu.audit {
            assert!(out == stock()?, "packing differs from reference")
        }
        eprintln!(
            "root pack {} {D} {pos} {b} {stride} {elapsed:.6} {}",
            src.0.len(),
            gpu.audit
        );
        Ok(out)
    }
}
impl<const D: usize> OpeningBatchKernel<Batch<'_>, F, D> for CpuBackend<F, E> {
    fn evaluate_and_fold_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: Batch<'_>,
        plan: OpeningFoldPlan<'_, F>,
    ) -> R<Vec<OpeningFoldOutput<F, D>>> {
        <Self as OpeningBatchKernel<_, F, D>>::evaluate_and_fold_batch(
            self,
            setup,
            src.blocks(),
            plan,
        )
    }
    fn decompose_fold_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: Batch<'_>,
        plan: DecomposeFoldBatchPlan<'_>,
    ) -> R<CpuFoldResponses> {
        let stock = || {
            <Self as OpeningBatchKernel<_, F, D>>::decompose_fold_batch(
                self,
                setup,
                src.blocks(),
                plan,
            )
        };
        let Some(gpu) = GPU.get() else { return stock() };
        let time = Instant::now();
        let DecomposeFoldBatchPlan::Sparse {
            challenges,
            num_positions_per_block: pos,
            num_digits: 1,
            log_basis: 16,
        } = plan
        else {
            return stock();
        };
        if D > 2048
            || !D.is_power_of_two()
            || !src.0.iter().all(|x| x.1.len().is_multiple_of(pos * D))
        {
            return stock();
        }
        let b = plan.validate_uniform_batch(src.0.iter().map(|x| x.1.len() / (pos * D)))?;
        let mut offsets = vec![];
        let mut mass = 0;
        for c in challenges {
            c.validate::<D>()?;
            let before = offsets.len();
            for (&j, &sign) in c.positions.iter().zip(&c.coeffs) {
                let k = if sign < 0 {
                    D as u32 - j
                } else {
                    2 * D as u32 - j
                };
                for _ in 0..sign.unsigned_abs() {
                    offsets.push(k)
                }
            }
            if mass == 0 {
                mass = offsets.len() - before
            }
            if mass == 0 || offsets.len() - before != mass {
                return stock();
            }
        }
        assert_eq!(offsets.len(), src.0.len() * b * mass);
        let folded = (gpu.fold)(&src.tiles(), D, pos, &offsets, mass);
        assert_eq!(folded.len(), D * pos);
        let out = CpuFoldResponses::sparse(DecomposeFoldWitness::from_centered_flat::<D>(folded)?);
        let elapsed = time.elapsed().as_secs_f64();
        if gpu.audit {
            assert!(out == stock()?, "Fold differs from reference")
        }
        eprintln!(
            "root fold {} {D} {pos} {b} {mass} {elapsed:.6} {}",
            src.0.len(),
            gpu.audit
        );
        Ok(out)
    }
}
