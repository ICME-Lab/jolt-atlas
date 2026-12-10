//! The indexed signed-sparse sampler: coordinate `i` of a draw from its own
//! SHAKE256 stream keyed by the seed and `i`. Whiteout's Σ-protocol verifier
//! recomputes its attempt challenges with it, and [`sample_challenge_ct`] is
//! its constant-time twin for the prover. Akita's fold challenges use the
//! transcript-message decoder ([`SparseChallengeStream`]) instead.
//!
//! [`sample_challenge_ct`]: crate::sample_challenge_ct
//! [`SparseChallengeStream`]: super::SparseChallengeStream

use super::position_sample::MAX_STACK_RING_DIM;
use super::signed_sparse::SignedSparseScratch;
use super::xof::{IndexedXofPrefix, XofCursor};
use super::{ChallengePolicy, MAX_OP_NORM_ATTEMPTS};
use crate::{OperatorNormRejection, SparseChallenge, SparseChallengeConfig};
use akita_error::AkitaError;
#[cfg(feature = "parallel")]
use jolt_field::solinas::parallel::*;

#[cfg(feature = "parallel")]
const PARALLEL_SAMPLING_WORK_THRESHOLD: usize = 1 << 14;

struct IndexedChallengeWorker {
    cursor: XofCursor,
    scratch: SignedSparseScratch,
    policy: ChallengePolicy,
}

impl IndexedChallengeWorker {
    fn new(cfg: &SparseChallengeConfig, policy: &ChallengePolicy) -> Result<Self, AkitaError> {
        Ok(Self {
            cursor: XofCursor::new(),
            scratch: SignedSparseScratch::try_new(cfg.weight())?,
            policy: policy.clone(),
        })
    }

    fn sample(
        &mut self,
        coordinate_index: u64,
        ring_d: usize,
        cfg: &SparseChallengeConfig,
        reset_cursor: &impl Fn(&mut XofCursor, u64),
    ) -> Result<SparseChallenge, AkitaError> {
        reset_cursor(&mut self.cursor, coordinate_index);
        let ChallengePolicy::OperatorNorm { threshold, table } = &self.policy else {
            self.scratch
                .sample(&mut self.cursor, ring_d, cfg.count_pm1, cfg.count_pm2)?;
            return self.scratch.try_take_challenge();
        };
        for _ in 0..MAX_OP_NORM_ATTEMPTS {
            self.scratch
                .sample(&mut self.cursor, ring_d, cfg.count_pm1, cfg.count_pm2)?;
            if table.accept_strict_parts(
                self.scratch.positions(),
                self.scratch.coeffs(),
                u64::from(*threshold),
            )? {
                return self.scratch.try_take_challenge();
            }
        }
        Err(AkitaError::InvalidInput(format!(
            "operator-norm rejection exceeded {MAX_OP_NORM_ATTEMPTS} attempts at coordinate {coordinate_index}"
        )))
    }

    #[cfg(test)]
    fn sample_from_prefix(
        &mut self,
        prefix: &IndexedXofPrefix,
        coordinate_index: u64,
        ring_d: usize,
        cfg: &SparseChallengeConfig,
    ) -> Result<SparseChallenge, AkitaError> {
        self.sample(coordinate_index, ring_d, cfg, &|cursor, index| {
            cursor.reset_indexed_prefix(prefix, index);
        })
    }
}

/// Sample `n` sparse challenges, coordinate `i` from its own SHAKE256 stream
/// keyed by `seed` and `i`, so coordinates are independent and parallel
/// sampling matches sequential sampling.
///
/// With `rejection`, each coordinate redraws until the challenge passes the
/// operator-norm test, failing after a fixed attempt budget.
///
/// The stream is `SHAKE256(seed || u64::to_le_bytes(i))`, with a 32-byte root.
/// This sampler is variable time and intended for public challenges. For an
/// unpublished prover attempt use [`crate::sample_challenge_ct`] instead.
///
/// # Errors
///
/// Rejects dimensions above 2048, invalid configurations or norm policies,
/// roots of the wrong length, unrepresentable output sizes, failed allocation,
/// and exhausted norm-filter attempts. An empty draw validates the dimension,
/// configuration, and norm policy, then returns without consuming or checking
/// the root.
pub fn sample_indexed_challenges_from_seed(
    seed: &[u8],
    ring_d: usize,
    n: usize,
    cfg: &SparseChallengeConfig,
    rejection: Option<OperatorNormRejection>,
) -> Result<Vec<SparseChallenge>, AkitaError> {
    if ring_d > MAX_STACK_RING_DIM {
        return Err(AkitaError::InvalidInput(format!(
            "ring dimension {ring_d} exceeds supported stack sampler limit ({MAX_STACK_RING_DIM})"
        )));
    }
    cfg.validate_dyn(ring_d).map_err(|error| {
        AkitaError::InvalidInput(format!("invalid sparse challenge config: {error}"))
    })?;
    let policy = ChallengePolicy::new(ring_d, cfg, rejection)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let _: u64 = u64::try_from(n - 1).map_err(|_| {
        AkitaError::InvalidSetup("sparse challenge coordinate index exceeds u64".into())
    })?;
    let prefix =
        IndexedXofPrefix::new(seed).map_err(|message| AkitaError::InvalidSetup(message.into()))?;
    sample_indexed_challenges_with_streams(ring_d, n, cfg, &policy, |cursor, coordinate_index| {
        cursor.reset_indexed_prefix(&prefix, coordinate_index);
    })
}

fn sample_indexed_challenges_with_streams<F>(
    ring_d: usize,
    n: usize,
    cfg: &SparseChallengeConfig,
    policy: &ChallengePolicy,
    reset_cursor: F,
) -> Result<Vec<SparseChallenge>, AkitaError>
where
    F: Fn(&mut XofCursor, u64) + Sync,
{
    let mut challenges = Vec::new();
    challenges.try_reserve_exact(n).map_err(|_| {
        AkitaError::InvalidInput("indexed sparse challenge allocation failed".into())
    })?;
    #[cfg(feature = "parallel")]
    {
        let work = n
            .checked_mul(cfg.weight())
            .ok_or_else(|| AkitaError::InvalidSetup("sparse challenge work overflow".into()))?;
        if work >= PARALLEL_SAMPLING_WORK_THRESHOLD {
            challenges.resize_with(n, || SparseChallenge {
                positions: Default::default(),
                coeffs: Default::default(),
            });
            challenges.par_iter_mut().enumerate().try_for_each_init(
                || None,
                |worker, (index, challenge)| {
                    let worker = match worker {
                        Some(worker) => worker,
                        None => worker.insert(IndexedChallengeWorker::new(cfg, policy)?),
                    };
                    let coordinate_index = u64::try_from(index).map_err(|_| {
                        AkitaError::InvalidSetup(
                            "sparse challenge coordinate index exceeds u64".into(),
                        )
                    })?;
                    *challenge = worker.sample(coordinate_index, ring_d, cfg, &reset_cursor)?;
                    Ok::<_, AkitaError>(())
                },
            )?;
            return Ok(challenges);
        }
    }
    let mut worker = IndexedChallengeWorker::new(cfg, policy)?;
    for index in 0..n {
        let coordinate_index = u64::try_from(index).map_err(|_| {
            AkitaError::InvalidSetup("sparse challenge coordinate index exceeds u64".into())
        })?;
        challenges.push(worker.sample(coordinate_index, ring_d, cfg, &reset_cursor)?);
    }
    Ok(challenges)
}

#[expect(clippy::indexing_slicing, clippy::unwrap_used, reason = "test code")]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        OperatorNormRejection, D128_SELECTIVE_L2_CHALLENGE_CONFIG,
        D64_SELECTIVE_L2_CHALLENGE_CONFIG,
    };

    /// Frozen output of Akita's pre-move sampler (`akita-challenges` at
    /// LayerZero-Labs/akita 7543f3ce8) for seed `0, 1, ..., 31`, `D = 64`, and
    /// three coordinates, as `(positions, coefficients)` per coordinate.
    type FrozenChallenges = [(&'static [u32], &'static [i8]); 3];

    const FROZEN_D64_PRODUCTION: FrozenChallenges = [
        (
            &[
                10, 45, 49, 11, 62, 34, 15, 23, 47, 22, 53, 61, 5, 59, 4, 24, 3, 33, 9, 50, 13, 54,
                48, 35, 56, 29, 55, 37, 32, 40, 14, 18, 28, 6, 43, 27, 42, 1, 58, 36, 2,
            ],
            &[
                -1, -1, -1, 1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, -1, 1, 1, 1, 1, -1, 1, -1, -1,
                -1, 1, -1, 1, -1, -1, -1, 1, -2, -2, 2, -2, 2, 2, 2, 2, 2, 2,
            ],
        ),
        (
            &[
                11, 41, 58, 31, 15, 23, 33, 57, 7, 36, 16, 54, 26, 40, 32, 8, 20, 12, 27, 39, 34,
                1, 46, 18, 19, 42, 29, 55, 44, 43, 14, 37, 53, 6, 45, 21, 35, 38, 56, 50, 51,
            ],
            &[
                1, -1, -1, -1, -1, 1, -1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, 1, -1, 1, -1,
                1, -1, 1, 1, 1, 1, 1, -1, 2, -2, 2, 2, 2, -2, -2, -2, -2, -2,
            ],
        ),
        (
            &[
                33, 30, 0, 61, 62, 48, 55, 9, 44, 2, 7, 58, 15, 4, 17, 45, 28, 26, 36, 53, 35, 56,
                39, 54, 43, 1, 25, 5, 21, 38, 8, 6, 27, 51, 40, 47, 3, 22, 14, 31, 16,
            ],
            &[
                1, 1, -1, 1, -1, -1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1, -1, -1,
                -1, 1, 1, -1, 1, -1, -1, -2, 2, -2, 2, 2, 2, -2, -2, 2, -2,
            ],
        ),
    ];

    /// The third coordinate's first draw fails the operator-norm test, so
    /// this vector also pins the redraw stream.
    const FROZEN_D64_SELECTIVE_L2: FrozenChallenges = [
        (
            &[
                10, 45, 49, 11, 62, 34, 15, 23, 47, 22, 53, 61, 5, 59, 4, 24, 3, 33, 9, 50, 13, 54,
                48, 35, 56, 29, 55, 37, 32, 40, 14, 18, 28, 6, 43, 27, 42, 1, 58, 36, 2, 60,
            ],
            &[
                -1, 1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, -1, 1, 1, 1, 1, -1, 1, -1, -1, -1, 1,
                -1, 1, -1, -1, -1, 1, -1, -1, 2, -2, 2, 2, 2, 2, 2, 2, 2, 2, -2,
            ],
        ),
        (
            &[
                11, 41, 58, 31, 15, 23, 33, 57, 7, 36, 16, 54, 26, 40, 32, 8, 20, 12, 27, 39, 34,
                1, 46, 18, 19, 42, 29, 55, 44, 43, 14, 37, 53, 6, 45, 21, 35, 38, 56, 50, 51, 17,
            ],
            &[
                -1, -1, -1, -1, 1, -1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, 1, -1, 1, -1, 1,
                -1, 1, 1, 1, 1, 1, -1, 1, -2, 2, 2, 2, -2, -2, -2, -2, -2, 2, -2,
            ],
        ),
        (
            &[
                24, 41, 25, 43, 58, 31, 35, 63, 23, 50, 40, 26, 17, 59, 37, 8, 45, 9, 51, 30, 55,
                33, 54, 49, 11, 7, 38, 15, 39, 19, 46, 16, 44, 42, 13, 14, 20, 6, 1, 57, 53, 0,
            ],
            &[
                -1, -1, -1, 1, -1, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1, -1, 1,
                -1, -1, -1, 1, 1, 1, -1, 2, -2, 2, -2, 2, -2, -2, -2, 2, -2, 2,
            ],
        ),
    ];

    fn assert_frozen(actual: &[SparseChallenge], expected: &FrozenChallenges) {
        assert_eq!(actual.len(), expected.len());
        for (challenge, (positions, coeffs)) in actual.iter().zip(expected) {
            assert_eq!(&challenge.positions[..], *positions);
            assert_eq!(&challenge.coeffs[..], *coeffs);
        }
    }

    #[test]
    fn indexed_sampling_matches_frozen_akita_vectors() {
        let seed: [u8; 32] = core::array::from_fn(|index| index as u8);
        let production = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        let plain = sample_indexed_challenges_from_seed(&seed, 64, 3, &production, None).unwrap();
        assert_frozen(&plain, &FROZEN_D64_PRODUCTION);

        let rejected = sample_indexed_challenges_from_seed(
            &seed,
            64,
            3,
            &D64_SELECTIVE_L2_CHALLENGE_CONFIG,
            Some(OperatorNormRejection::D64_SELECTIVE_L2),
        )
        .unwrap();
        assert_frozen(&rejected, &FROZEN_D64_SELECTIVE_L2);
    }

    #[test]
    fn rejects_oversized_ring_dimension_and_invalid_config() {
        let cfg = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        let seed = [0u8; 32];
        for ring_d in [2 * MAX_STACK_RING_DIM, 4] {
            assert!(matches!(
                sample_indexed_challenges_from_seed(&seed, ring_d, 1, &cfg, None),
                Err(AkitaError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn indexed_draw_matches_individual_coordinate_streams() {
        let ring_d = 64;
        let cfg = SparseChallengeConfig::production_for_ring_dim(ring_d).unwrap();
        let seed = [11u8; 32];
        let challenge_count = 257;
        let indexed =
            sample_indexed_challenges_from_seed(&seed, ring_d, challenge_count, &cfg, None)
                .unwrap();
        let policy = ChallengePolicy::new(ring_d, &cfg, None).unwrap();
        let prefix = IndexedXofPrefix::new(&seed).unwrap();
        let expected = (0..challenge_count)
            .map(|index| {
                IndexedChallengeWorker::new(&cfg, &policy)
                    .unwrap()
                    .sample_from_prefix(&prefix, index as u64, ring_d, &cfg)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(indexed, expected);
        assert_ne!(indexed[0], indexed[1]);
    }

    #[test]
    fn reprogramming_one_coordinate_leaves_every_other_coordinate_unchanged() {
        let seed = [23u8; 32];
        let alternate_seed = [29u8; 32];
        let prefix = IndexedXofPrefix::new(&seed).unwrap();
        let alternate_prefix = IndexedXofPrefix::new(&alternate_seed).unwrap();
        let reprogrammed = 7usize;

        let batch_sizes: &[usize] = if cfg!(feature = "parallel") {
            &[12, 400]
        } else {
            &[12]
        };

        for (ring_d, cfg, rejection) in [
            (
                64,
                SparseChallengeConfig::production_for_ring_dim(64).unwrap(),
                None,
            ),
            (
                64,
                D64_SELECTIVE_L2_CHALLENGE_CONFIG,
                Some(OperatorNormRejection::D64_SELECTIVE_L2),
            ),
        ] {
            let policy = ChallengePolicy::new(ring_d, &cfg, rejection).unwrap();
            let expected_reprogrammed = IndexedChallengeWorker::new(&cfg, &policy)
                .unwrap()
                .sample_from_prefix(&alternate_prefix, reprogrammed as u64, ring_d, &cfg)
                .unwrap();

            for &batch_size in batch_sizes {
                let before =
                    sample_indexed_challenges_from_seed(&seed, ring_d, batch_size, &cfg, rejection)
                        .unwrap();
                let forked = sample_indexed_challenges_with_streams(
                    ring_d,
                    before.len(),
                    &cfg,
                    &policy,
                    |cursor, coordinate_index| {
                        let chosen = if coordinate_index == reprogrammed as u64 {
                            &alternate_prefix
                        } else {
                            &prefix
                        };
                        cursor.reset_indexed_prefix(chosen, coordinate_index);
                    },
                )
                .unwrap();

                assert_eq!(forked.len(), before.len());
                for index in 0..forked.len() {
                    if index == reprogrammed {
                        assert_ne!(forked[index], before[index]);
                        assert_eq!(forked[index], expected_reprogrammed);
                    } else {
                        assert_eq!(forked[index], before[index]);
                    }
                }
            }
        }
    }

    #[test]
    fn indexed_operator_rejection_uses_independent_coordinate_streams() {
        let seed = [31u8; 32];
        for (ring_d, cfg, rejection) in [
            (
                64,
                D64_SELECTIVE_L2_CHALLENGE_CONFIG,
                OperatorNormRejection::D64_SELECTIVE_L2,
            ),
            (
                128,
                D128_SELECTIVE_L2_CHALLENGE_CONFIG,
                OperatorNormRejection::D128_SELECTIVE_L2,
            ),
        ] {
            let indexed =
                sample_indexed_challenges_from_seed(&seed, ring_d, 8, &cfg, Some(rejection))
                    .unwrap();
            let policy = ChallengePolicy::new(ring_d, &cfg, Some(rejection)).unwrap();
            let prefix = IndexedXofPrefix::new(&seed).unwrap();
            let individual = (0..8)
                .map(|index| {
                    IndexedChallengeWorker::new(&cfg, &policy)
                        .unwrap()
                        .sample_from_prefix(&prefix, index, ring_d, &cfg)
                        .unwrap()
                })
                .collect::<Vec<_>>();
            assert_eq!(indexed, individual);
            assert!(indexed.iter().all(|challenge| {
                challenge.positions.len() == cfg.weight()
                    && challenge.coeffs.iter().filter(|&&c| c.abs() == 1).count() == cfg.count_pm1
                    && challenge.coeffs.iter().filter(|&&c| c.abs() == 2).count() == cfg.count_pm2
            }));
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn indexed_parallel_and_sequential_sampling_match() {
        let ring_d = 64;
        let cfg = SparseChallengeConfig::production_for_ring_dim(ring_d).unwrap();
        let seed = [37u8; 32];
        let challenge_count = 400;
        let parallel =
            sample_indexed_challenges_from_seed(&seed, ring_d, challenge_count, &cfg, None)
                .unwrap();
        let policy = ChallengePolicy::new(ring_d, &cfg, None).unwrap();
        let prefix = IndexedXofPrefix::new(&seed).unwrap();
        let mut worker = IndexedChallengeWorker::new(&cfg, &policy).unwrap();
        let sequential = (0..challenge_count)
            .map(|index| worker.sample_from_prefix(&prefix, index as u64, ring_d, &cfg))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(parallel, sequential);
    }
    #[test]
    fn indexed_heap_challenges_reserve_exact_weight() {
        let ring_d = MAX_STACK_RING_DIM;
        let weight = ring_d - 1;
        let cfg = SparseChallengeConfig {
            count_pm1: weight,
            count_pm2: 0,
        };
        // With Rayon enabled, nine draws cross the parallel work threshold.
        for n in [1, 9] {
            let challenges =
                sample_indexed_challenges_from_seed(&[0; 32], ring_d, n, &cfg, None).unwrap();
            for challenge in challenges {
                assert!(challenge.positions.spilled());
                assert!(challenge.coeffs.spilled());
                assert_eq!(challenge.positions.len(), weight);
                assert_eq!(challenge.coeffs.len(), weight);
                assert_eq!(challenge.positions.capacity(), weight);
                assert_eq!(challenge.coeffs.capacity(), weight);
            }
        }
    }

    #[test]
    fn rejects_malformed_roots_policies_and_output_sizes() {
        let cfg = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        for seed in [&[][..], &[0; 31][..], &[0; 33][..]] {
            assert!(matches!(
                sample_indexed_challenges_from_seed(seed, 64, 1, &cfg, None),
                Err(AkitaError::InvalidSetup(_))
            ));
        }
        for n in [0, 1] {
            for mismatched_cfg in [&cfg, &D64_SELECTIVE_L2_CHALLENGE_CONFIG] {
                assert!(matches!(
                    sample_indexed_challenges_from_seed(
                        &[0; 32],
                        64,
                        n,
                        mismatched_cfg,
                        Some(OperatorNormRejection::D128_SELECTIVE_L2),
                    ),
                    Err(AkitaError::InvalidSetup(_))
                ));
            }
        }
        assert!(sample_indexed_challenges_from_seed(&[0; 32], 64, usize::MAX, &cfg, None).is_err());
        let overflow = SparseChallengeConfig {
            count_pm1: usize::MAX,
            count_pm2: 1,
        };
        assert!(sample_indexed_challenges_from_seed(&[0; 32], 64, 1, &overflow, None).is_err());
        assert!(sample_indexed_challenges_from_seed(&[], 64, 0, &cfg, None)
            .unwrap()
            .is_empty());
        assert!(sample_indexed_challenges_from_seed(
            &[],
            64,
            0,
            &D64_SELECTIVE_L2_CHALLENGE_CONFIG,
            Some(OperatorNormRejection::D64_SELECTIVE_L2),
        )
        .unwrap()
        .is_empty());
    }
}
