//! Owning CPU execution backend for the Akita PCS.
//!
//! This crate owns prover-side polynomial backends, setup artifacts, recursive
//! witness construction, ring-switch handoff, and Akita-specific sumcheck
//! provers. Config and schedule policy live in `akita-config`.

pub(crate) mod arithmetic;
mod cache;
pub(crate) mod commitment;
pub(crate) mod kernels;
pub(crate) mod opaque;
mod portable_witness;
pub(crate) mod setup;
pub(crate) mod sources;
mod validation;
pub use portable_witness::{CompressionWitnessFragment, PortableWitnessPatch};

use akita_algebra::CyclotomicRing;
use akita_error::{checked, AkitaError};
use akita_types::RingVec;
use jolt_field::Field;

pub(crate) use akita_prover::protocol;
pub use commitment::{
    GroupContext, PortableCompressionOutput, PortableCompressionState, SetupPrefixProverRegistry,
    SetupPrefixSlot,
};
pub use opaque::standalone;
pub use opaque::{
    evaluate_root_polynomial, CpuBackend, CpuExportPacket, CpuImportPacket, CpuPacketDescriptor,
    CpuPacketSections, PreparedCrtNttProfile, PreparedNttCacheMetric, RootPolyMeta, RootPolyShape,
    RootPolynomialEvaluator, SuccessorEncoding, SuccessorSection, SuccessorSectionDescriptor,
};
pub use opaque::{CommitOutput, CommitmentHandle, CpuSource, SourceHandle};
pub use setup::AkitaProverSetup;
pub use sources::{DensePoly, OneHotIndex, OneHotPoly, OneHotSource};

/// Extension contracts for application-owned CPU polynomial sources.
///
/// Sources imported through this module are still consumed and retained behind
/// the owning backend's opaque handles; only their source-specific streaming
/// kernels remain application-defined.
#[doc(hidden)]
#[allow(missing_docs)]
pub mod custom_source {
    pub use crate::arithmetic::{ComputeBackendSetup, CpuPreparedSetup};
    pub use crate::commitment::{
        cpu_external_inner_commitment_capability, cpu_external_inner_prepared_setup,
        AvailablePolynomialTypes, BackendKindId, CommitSourceClass, CommitSourceDescriptor,
        CommitmentSource, ExternalInnerCommitmentCapability, ExternalInnerCommitmentInput,
        ExternalInnerCommitmentOperation, ExternalOperationIdentity, PolynomialRepresentation,
        PolynomialTypeSelection, PreparedExternalInnerCommitment, SignedBlockDecoder, SignedBlocks,
    };
    pub use crate::opaque::{
        aggregate_decompose_fold_witnesses, CommitInnerPlan, CpuFoldResponses,
        DecomposeFoldBatchPlan, DecomposeFoldPlan, DecomposeFoldWitness, OpeningBatchKernel,
        OpeningFoldKernel, OpeningFoldOutput, OpeningFoldPlan,
        SubringCoefficientPackingBatchKernel, SubringCoefficientPackingPartials,
        SubringCoefficientPackingPlan,
    };
    pub use crate::sources::onehot::OneHotBatchView;
    pub use crate::sources::poly::{
        RootOpeningSource, RootPolyMeta, RootPolyShape, SourceCoefficients,
    };
    pub use crate::sources::poly_helpers::fill_rotated_challenge;
    pub use crate::sources::signed_blocks::SignedBlockPoly;
}

/// Arithmetic and sumcheck entry points for the crate's standalone benchmarks.
///
/// These exports are available with default features disabled, including in
/// the serial and parallel release Clippy lanes.
#[doc(hidden)]
pub mod benchmark_support {
    pub use crate::arithmetic::extension_opening_reduction::tensor_column_partials_from_base_evals;
    pub use crate::kernels::linear::{
        centered_quotient_rows_with_i16_tail, fused_split_eq_quotients_prover_bounds,
        mat_vec_mul_ntt_digits_i8, FusedQuotientRows,
    };
    pub use crate::opaque::sumcheck::digit_range::LowBasisRangeCheckProver;
    pub use crate::opaque::sumcheck::relation_range_image::{
        DenseRelationWeights, PreparedProverLinearTerms, RelationRangeImageProver,
        RelationWeightOracle,
    };
    pub use crate::sources::packed_digits::PackedSignedDigits;
    pub use crate::sources::poly_helpers::balanced_ring_decompose_fold_partitioned;
}

/// Prover-side output of the inner Ajtai commit step.
///
/// Ring dimension is stored by the single flat A-ring buffer. Public commit
/// parameters own the source-block and row boundaries.
pub(crate) fn typed_inner_rows<F: Field, const D: usize>(
    recomposed_inner_rows: Vec<Vec<CyclotomicRing<F, D>>>,
) -> Result<RingVec<F>, AkitaError> {
    let row_count = checked::sum(recomposed_inner_rows.iter().map(Vec::len))
        .ok_or_else(|| AkitaError::Internal("inner commitment row count overflow".into()))?;
    let coefficient_count = checked::product([row_count, D]).ok_or_else(|| {
        AkitaError::Internal("inner commitment coefficient count overflow".into())
    })?;
    let mut coefficients = Vec::with_capacity(coefficient_count);
    for block in recomposed_inner_rows {
        for row in block {
            coefficients.extend_from_slice(row.coefficients());
        }
    }
    RingVec::from_coeffs_with_ring_dim(coefficients, D)
}

#[cfg(test)]
mod tests;
