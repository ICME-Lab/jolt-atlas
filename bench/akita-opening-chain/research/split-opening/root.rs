//! I0567. The same registered representation and a different root opening batch view.
use super::{elapsed, sc, E, F, K, M};
use akita_cpu_backend::CpuBackend;
use akita_error::AkitaError;
use akita_params::BasisMode;
use akita_pcs::custom_source::*;
use jolt_field::Zero;
use rayon::prelude::*;
use std::{borrow::Cow, sync::OnceLock, time::Instant};
type R<T> = Result<T, AkitaError>;
type Part = SubringCoefficientPackingPartials<F>;
static HALF: OnceLock<Vec<E>> = OnceLock::new();
pub(super) static POINT: OnceLock<Vec<E>> = OnceLock::new();
pub(super) fn method() -> u8 {
    let m = std::env::var("AKITA_ROOT").unwrap().parse().unwrap();
    assert!(m <= 3);
    m
}
pub(super) fn retain(v: Vec<E>, t: E) -> Vec<E> {
    assert_eq!(v.len(), M * 2 * K);
    let out = v
        .par_chunks_exact(2 * K)
        .flat_map_iter(|x| x[..K].iter().zip(&x[K..]).map(|(&a, &b)| a + t * (b - a)))
        .collect();
    assert!(HALF.set(v).is_ok());
    out
}
pub(super) struct Source(pub(super) usize, pub(super) SignedBlockPoly);
pub(super) struct Batch<'a>(&'a [&'a Source]);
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
        20
    }
}
impl<const D: usize> RootPolyShape<F, D> for Source {
    fn num_ring_elems(&self) -> usize {
        (1 << 20) / D
    }
}
impl<const D: usize> RootOpeningSource<F, D> for Source {
    type OpeningView<'a> = SignedBlocks<'a>;
    type OpeningBatchView<'a> = Batch<'a>;
    fn opening_view(&self) -> R<SignedBlocks<'_>> {
        Ok(self.1.blocks())
    }
    fn opening_batch<'a>(ps: &'a [&'a Self]) -> R<Batch<'a>> {
        assert_eq!(ps.len(), M);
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
        let start = Instant::now();
        plan.validate::<D>(20)?;
        let p = plan.tables.point();
        let x = POINT.get().unwrap();
        let l = p.packing_point().len();
        assert!(
            D == K
                && p.basis() == BasisMode::Lagrange
                && p.num_live_blocks() == 2
                && p.num_positions_per_block() == 512
        );
        assert!(
            p.packing_point() == &x[..l]
                && p.tail_point() == &x[l..10]
                && p.position_point() == &x[10..19]
                && p.block_point() == &x[19..]
        );
        let stock = || {
            <Self as SubringCoefficientPackingBatchKernel<_,F,E,D>>::coefficient_packing_partials_batch(self,setup,src.blocks(),plan)
        };
        let ans = if method() == 0 {
            stock()?
        } else {
            let z = sc::equality(&x[..l]);
            let y = HALF.get().unwrap();
            let values = y
                .par_chunks_exact(z.len())
                .map(|v| v.iter().zip(&z).fold(E::zero(), |r, (&a, &w)| r + a * w))
                .collect::<Vec<_>>();
            let n = K / z.len();
            let out = values
                .chunks_exact(2 * n)
                .map(|v| {
                    let mut coordinates = Vec::with_capacity(4 * n);
                    for half in v.chunks_exact(n) {
                        for k in 0..2 {
                            coordinates.extend(half.iter().map(|x| x.coeffs[k]));
                        }
                    }
                    Part::new(p.geometry(), 2, coordinates)
                })
                .collect::<R<Vec<_>>>()?;
            if method() == 3 {
                assert!(out == stock()?, "native packing mismatch");
            }
            out
        };
        eprintln!("packing,{l},{}", elapsed(start));
        Ok(ans)
    }
}
impl<const D: usize> OpeningBatchKernel<Batch<'_>, F, D> for CpuBackend<F, E> {
    fn evaluate_and_fold_batch(
        &self,
        _: Option<&CpuPreparedSetup<F>>,
        _: Batch<'_>,
        _: OpeningFoldPlan<'_, F>,
    ) -> R<Vec<OpeningFoldOutput<F, D>>> {
        Err(AkitaError::InvalidInput("unexpected dense opening".into()))
    }
    fn decompose_fold_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: Batch<'_>,
        plan: DecomposeFoldBatchPlan<'_>,
    ) -> R<CpuFoldResponses> {
        let begin = Instant::now();
        let stock = || {
            <Self as OpeningBatchKernel<_, F, D>>::decompose_fold_batch(
                self,
                setup,
                src.blocks(),
                plan,
            )
        };
        let DecomposeFoldBatchPlan::Sparse {
            challenges,
            num_positions_per_block: pos,
            num_digits,
            log_basis,
        } = plan
        else {
            panic!("chunked Fold")
        };
        assert_eq!(
            (D, pos, num_digits, log_basis, challenges.len()),
            (1024, 512, 2, 7, 2 * M)
        );
        assert_eq!(plan.validate_uniform_batch(src.0.iter().map(|_| 2))?, 2);
        let mut offsets = vec![];
        let mut mass = 0;
        for c in challenges {
            c.validate::<D>()?;
            let before = offsets.len();
            for (&j, &sign) in c.positions.iter().zip(&c.coeffs) {
                assert!(j < 1024 && matches!(sign, -2 | -1 | 1 | 2));
                let index = if sign < 0 { 1024 - j } else { 2048 - j };
                for _ in 0..sign.unsigned_abs() {
                    offsets.push(index);
                }
            }
            if mass == 0 {
                mass = offsets.len() - before;
            }
            assert!(mass > 0 && mass <= 53 && offsets.len() - before == mass);
        }
        let out = if method() < 2 {
            stock()?
        } else {
            let z = super::gpu::sparse(&offsets, mass);
            assert_eq!(z.len(), 512 * 2 * K);
            for v in z.chunks_exact(2 * K) {
                assert!(v[..K].iter().all(|x| x.unsigned_abs() < 1 << 20));
                assert!(v[K..].iter().all(|x| x.unsigned_abs() < 1 << 18));
            }
            let out = CpuFoldResponses::sparse(DecomposeFoldWitness::from_centered_flat::<D>(z)?);
            if method() == 3 {
                assert!(out == stock()?, "native sparse Fold mismatch");
            }
            out
        };
        eprintln!("sparse,{mass},{}", elapsed(begin));
        Ok(out)
    }
}
