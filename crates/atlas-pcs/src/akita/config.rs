//! Direct Akita PCS configuration for Atlas signed base-4 witnesses (`[-2, 1]`).

use akita_challenges::FoldChallengeDistribution;
use akita_config::proof_optimized::fp128;
use akita_config::{CommitmentConfig, RingDimensionSchedule};
use akita_error::AkitaError;
use akita_params::sis::CommittedSourceClass;
use akita_params::{ChunkedWitnessCfg, DecompositionParams, SisModulusProfileId};

/// Non-chunked witness layout used by [`AtlasSigned2`].
pub const ATLAS_SIGNED2_CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// Tight `log_commit_bound = 2` (`[-2, 1]`, single balanced digit) preset over
/// `Prime128Offset6A23801F` for Atlas packed super-polynomials.
///
/// Every Atlas witness packs into `[-2, 1]`:
/// - base-4 remainder digits `d ∈ {0, 1, 2, 3}` are shifted to `d - 2 ∈ {-2, -1, 0, 1}`,
/// - `i32`/`u64` advice polynomials are decomposed into 16 or 32 shifted base-4 digits,
/// - one-hot lookup indicators `h ∈ {0, 1}` already lie in `[-2, 1]`.
///
/// With `log_commit_bound = 2` and `log_basis = 3`, the inner Ajtai commitment has
/// `num_digits = 1` (zero gadget decomposition) and uses the fast exact `i8` CRT-NTT commit.
#[derive(Clone, Copy, Debug, Default)]
pub struct AtlasSigned2;

impl CommitmentConfig for AtlasSigned2 {
    type Field = fp128::Field;
    type ExtField = fp128::Field;

    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule =
        <fp128::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE;

    fn decomposition() -> DecompositionParams {
        DecompositionParams {
            log_basis: 3,
            log_commit_bound: 2,
            log_open_bound: Some(128),
        }
    }

    fn ring_challenge_config(d: usize) -> Result<FoldChallengeDistribution, AkitaError> {
        <fp128::Dense as CommitmentConfig>::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> SisModulusProfileId {
        <fp128::Dense as CommitmentConfig>::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        <fp128::Dense as CommitmentConfig>::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        <fp128::Dense as CommitmentConfig>::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        CommittedSourceClass::BalancedSignedDigit
    }

    fn schedule_family_name() -> &'static str {
        "atlas_fp128_signed2"
    }
}
