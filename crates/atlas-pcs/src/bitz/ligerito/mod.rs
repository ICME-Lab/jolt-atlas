//! Ligerito (Novakovic and Angeris, ePrint 2025/1187): a commitment to a multilinear polynomial
//! over `F_{2^128}` and a proof of one inner-product claim `Σ_b w(b)·f(b) = α` against it.
//!
//! The polynomial's values are a row-major matrix: the first `k'` variables index the columns
//! and the rest the rows. The columns are Reed–Solomon encoded and the rows of the encoded
//! matrix committed in a Merkle tree. A sumcheck over the column variables folds the matrix to
//! one column, which is committed the same way at the next level; the verifier then opens
//! random rows of the level before, folds them with the same challenges, and adds "this symbol
//! of the next level's codeword is that value" to the running sumcheck claim. The last fold is
//! sent in the clear.
//!
//! Soundness is in the unique-decoding regime: `queries` is chosen so that a word farther than
//! half the distance from the code survives with probability below the target, and each
//! challenge is preceded by proof of work covering the terms that are `O(block length / 2^128)`.

use super::gf128::Gf128;
use super::merkle::Digest;
use common::impl_canonical_struct;

pub mod prover;
pub mod verifier;

/// The shape and security parameters of one opening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// The number of variables of the committed polynomial.
    pub num_vars: usize,
    /// The number of variables folded at each committed level.
    pub folds: Vec<usize>,
    /// `log2` of the inverse code rate at every level.
    pub log_inv_rate: usize,
    /// The number of rows opened at each level.
    pub queries: usize,
    /// Proof-of-work bits required before sampling each level's query indices.
    pub query_pow_bits: u32,
    /// The security target in bits.
    pub target_bits: u32,
}

/// Default `log2` of the inverse RS code rate (rate 1/4: 0.678 soundness bits per query).
const DEFAULT_LOG_INV_RATE: usize = 2;
/// Default per-level query proof-of-work bits (~0.5 ms per level in parallel BLAKE3).
const DEFAULT_QUERY_POW_BITS: u32 = 16;
/// Folding stops once at most this many variables remain; they are sent in the clear.
const MAX_FINAL_VARS: usize = 11;
/// The fewest variables left after the first level, so its code has a message to encode.
const MIN_ROW_VARS: usize = 3;

/// Expected number of distinct leaves drawn in `queries` i.i.d. uniform draws from `2^depth`.
fn expected_unique_leaves(depth: usize, queries: usize) -> f64 {
    let leaves = (1u64 << depth.min(62)) as f64;
    leaves * (1.0 - (1.0 - 1.0 / leaves).powi(queries as i32))
}

/// Expected number of sibling hashes in a deduplicated binary Merkle multi-proof for `queries`
/// i.i.d. uniform leaves in a tree of `2^depth` leaves.
fn expected_multiproof_hashes(depth: usize, queries: usize) -> f64 {
    let n = (1u64 << depth.min(62)) as f64;
    let q = queries as i32;
    let mut total = 0.0;
    for h in 0..depth {
        let pairs = (1u64 << (depth - h - 1).min(62)) as f64;
        let p_one_miss = (1.0 - (1u64 << h.min(62)) as f64 / n).powi(q);
        let p_both_miss = if h + 1 < depth {
            (1.0 - (1u64 << (h + 1).min(62)) as f64 / n).powi(q)
        } else {
            0.0
        };
        total += pairs * 2.0 * (p_one_miss - p_both_miss);
    }
    total
}

impl Schedule {
    /// The schedule for a polynomial of `num_vars ≥ 4` variables, choosing the fold schedule
    /// that minimizes expected proof size at unique-decoding soundness `target_bits`.
    pub fn new(num_vars: usize, target_bits: u32) -> Option<Self> {
        Self::with_rate_and_pow(
            num_vars,
            DEFAULT_LOG_INV_RATE,
            DEFAULT_QUERY_POW_BITS.min(target_bits / 4),
            target_bits,
        )
    }

    /// Build a schedule with explicit `log_inv_rate` and per-level `query_pow_bits`.
    pub fn with_rate_and_pow(
        num_vars: usize,
        log_inv_rate: usize,
        query_pow_bits: u32,
        target_bits: u32,
    ) -> Option<Self> {
        if num_vars <= MIN_ROW_VARS || log_inv_rate == 0 {
            return None;
        }
        let per_query = -((1.0 + 0.5f64.powi(log_inv_rate as i32)) / 2.0).log2();
        let max_levels = num_vars.saturating_sub(MIN_ROW_VARS).min(7);
        let mut best: Option<(f64, Schedule)> = None;

        for levels in 1..=max_levels {
            let level_bits = (levels as f64).log2();
            let req_bits = (target_bits as f64 - query_pow_bits as f64 + level_bits).max(0.0);
            let queries = (req_bits / per_query).ceil().max(1.0) as usize;

            // DP over (levels_left, remaining_vars) -> (min_bytes, best_fold).
            let mut dp = vec![vec![(f64::INFINITY, 0usize); num_vars + 1]; levels + 1];
            for (final_vars, slot) in dp[0]
                .iter_mut()
                .enumerate()
                .take(MAX_FINAL_VARS.min(num_vars) + 1)
                .skip(1)
            {
                *slot = (((1usize << final_vars) * 16) as f64, 0);
            }
            for lvls_left in 1..=levels {
                for rem in 1..=num_vars {
                    let min_row = if lvls_left == levels { MIN_ROW_VARS } else { 1 };
                    let min_fold = if rem <= 6 { 1 } else { 2 };
                    let max_fold = 6.min(rem.saturating_sub(min_row));
                    for fold in min_fold..=max_fold {
                        let next_rem = rem - fold;
                        let tail_cost = dp[lvls_left - 1][next_rem].0;
                        if !tail_cost.is_finite() {
                            continue;
                        }
                        let depth = next_rem + log_inv_rate;
                        let row_bytes =
                            expected_unique_leaves(depth, queries) * ((1usize << fold) * 16) as f64;
                        let mp_bytes = expected_multiproof_hashes(depth, queries) * 32.0;
                        let overhead = (fold * 40 + 64) as f64;
                        let total = row_bytes + mp_bytes + overhead + tail_cost;
                        if total < dp[lvls_left][rem].0 {
                            dp[lvls_left][rem] = (total, fold);
                        }
                    }
                }
            }
            let cost = dp[levels][num_vars].0;
            if cost.is_finite() && best.as_ref().is_none_or(|(b, _)| cost < *b) {
                let mut folds = Vec::with_capacity(levels);
                let mut rem = num_vars;
                for lvls_left in (1..=levels).rev() {
                    let fold = dp[lvls_left][rem].1;
                    folds.push(fold);
                    rem -= fold;
                }
                best = Some((
                    cost,
                    Self {
                        num_vars,
                        folds,
                        log_inv_rate,
                        queries,
                        query_pow_bits,
                        target_bits,
                    },
                ));
            }
        }
        best.map(|(_, schedule)| schedule)
    }

    /// A word outside the unique-decoding radius passes one query with probability at most
    /// `(1 + rate) / 2`: `−log2` of that.
    fn per_query_bits(&self) -> f64 {
        -((1.0 + 0.5f64.powi(self.log_inv_rate as i32)) / 2.0).log2()
    }

    /// `−log2` of the probability per unit proof-of-work that some level's queries all miss a
    /// word outside the unique-decoding radius, by a union bound over the levels.
    pub fn query_error_bits(&self) -> f64 {
        self.queries as f64 * self.per_query_bits() + self.query_pow_bits as f64
            - (self.levels() as f64).log2()
    }

    pub fn levels(&self) -> usize {
        self.folds.len()
    }

    /// The number of row variables of level `level`: those left after its fold.
    pub fn row_vars(&self, level: usize) -> Option<usize> {
        let folded: usize = self.folds.get(..=level)?.iter().sum();
        self.num_vars.checked_sub(folded)
    }

    /// The number of variables sent in the clear after the last level.
    pub fn final_vars(&self) -> usize {
        self.num_vars - self.folds.iter().sum::<usize>()
    }

    /// `log2` of the block length of level `level`.
    pub fn log_block(&self, level: usize) -> Option<usize> {
        Some(self.row_vars(level)? + self.log_inv_rate)
    }

    /// The proof-of-work bits before each sumcheck challenge of `level`. A round's error is at
    /// most `(block length + 2) / 2^128`: the degree-2 sumcheck round and the proximity gap of
    /// folding the interleaved word by one more variable.
    pub fn round_pow_bits(&self, level: usize) -> Option<u32> {
        let field_bits = 128u32;
        let error_bits = self.log_block(level)? as u32 + 1;
        Some((self.target_bits + error_bits).saturating_sub(field_bits))
    }

    /// The proof-of-work bits before a batching challenge, whose error is at most
    /// `queries / 2^128`.
    pub fn batch_pow_bits(&self) -> u32 {
        let field_bits = 128u32;
        let error_bits = usize::BITS - self.queries.leading_zeros();
        (self.target_bits + error_bits).saturating_sub(field_bits)
    }
}

/// The deduplicated opened rows of one level's encoded matrix and their Merkle multi-proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelOpening {
    /// Concatenated rows for the sorted, deduplicated queried indices (`unique_rows * width`).
    pub rows: Vec<Gf128>,
    /// Deduplicated Merkle multi-proof sibling hashes authenticating `rows`.
    pub proof: Vec<Digest>,
}

impl_canonical_struct!([] LevelOpening { rows, proof });

/// A Ligerito opening proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    /// The Merkle roots of the levels after the first, whose root is the commitment.
    pub roots: Vec<Digest>,
    /// Each sumcheck round's message `(h(0), leading coefficient)`, all levels in order.
    pub rounds: Vec<[Gf128; 2]>,
    /// The last fold, in the clear.
    pub final_values: Vec<Gf128>,
    /// The opened rows and Merkle multi-proof of each level.
    pub openings: Vec<LevelOpening>,
    /// The proof-of-work nonces, in the order the challenges they guard are drawn: one per
    /// sumcheck round and one per batching challenge.
    pub nonces: Vec<u64>,
}

impl_canonical_struct!([] Proof { roots, rounds, final_values, openings, nonces });

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::multilinear::{eq_table, inner_product};
    use atlas_algebra::serialize::{from_bytes, to_bytes};
    use atlas_algebra::utils::errors::ProofVerifyError;
    use atlas_transcript::{
        Blake2bProver as Prover, Blake2bVerifier as Verifier, ProvingTranscript, Transcript,
        VerifyingTranscript,
    };
    use rand::{rngs::StdRng, RngCore, SeedableRng};

    fn random(rng: &mut StdRng) -> Gf128 {
        Gf128(((rng.next_u64() as u128) << 64) | rng.next_u64() as u128)
    }

    struct Instance {
        schedule: Schedule,
        root: Digest,
        point: Vec<Gf128>,
        claim: Gf128,
        proof: Proof,
        narg: Vec<u8>,
    }

    /// Commits to a random polynomial and proves its evaluation at a random point, the weight
    /// being the `eq` table of the point.
    fn instance(num_vars: usize, seed: u64) -> Instance {
        let mut rng = StdRng::seed_from_u64(seed);
        let schedule = Schedule::new(num_vars, 128).unwrap();
        let values: Vec<Gf128> = (0..1usize << num_vars).map(|_| random(&mut rng)).collect();
        let point: Vec<Gf128> = (0..num_vars).map(|_| random(&mut rng)).collect();
        let weights = eq_table(&point);
        let claim = inner_product(&weights, &values);
        let (root, level) = prover::commit(&values, &schedule);
        let mut transcript = Prover::new(b"ligerito-test");
        transcript.append_bytes(&root);
        let proof = prover::prove(&values, weights, &level, &schedule, &mut transcript);
        Instance {
            schedule,
            root,
            point,
            claim,
            proof,
            narg: transcript.into_narg(),
        }
    }

    fn check(
        instance: &Instance,
        root: &Digest,
        claim: Gf128,
        proof: &Proof,
    ) -> Result<(), ProofVerifyError> {
        let mut transcript = Verifier::new(b"ligerito-test", instance.narg.clone());
        transcript.append_bytes(root);
        let point = &instance.point;
        let tail = |challenges: &[Gf128]| {
            // eq(point, (challenges, z)) = eq(point_low, challenges) · eq(point_high, z).
            let (low, high) = point.split_at(challenges.len());
            let scalar = low
                .iter()
                .zip(challenges)
                .fold(Gf128::ONE, |acc, (&p, &r)| {
                    acc * (p * r + (Gf128::ONE + p) * (Gf128::ONE + r))
                });
            Ok(eq_table(high).into_iter().map(|w| scalar * w).collect())
        };
        verifier::verify(
            root,
            claim,
            tail,
            proof,
            &instance.schedule,
            &mut transcript,
        )
    }

    #[test]
    fn schedules_fold_down_to_a_short_tail() {
        for num_vars in 4..=24 {
            let schedule = Schedule::new(num_vars, 128).unwrap();
            assert!(schedule.final_vars() >= 1 && schedule.final_vars() <= MAX_FINAL_VARS);
            assert!(schedule.folds.iter().all(|&fold| fold >= 1));
            assert_eq!(
                schedule.folds.iter().sum::<usize>() + schedule.final_vars(),
                num_vars
            );
            assert!(
                schedule.query_error_bits() >= 128.0,
                "num_vars={num_vars}: query_error_bits={}",
                schedule.query_error_bits()
            );
        }
        assert!(Schedule::new(3, 128).is_none());
    }

    #[test]
    fn evaluation_claims_verify() {
        for num_vars in [4, 5, 7, 10, 13] {
            let instance = instance(num_vars, num_vars as u64);
            check(&instance, &instance.root, instance.claim, &instance.proof)
                .unwrap_or_else(|e| panic!("num_vars = {num_vars}: {e}"));
            let bytes = to_bytes(&instance.proof).unwrap();
            assert_eq!(from_bytes::<Proof>(&bytes).unwrap(), instance.proof);
        }
    }

    #[test]
    fn wrong_statements_are_rejected() {
        let instance = instance(10, 1);
        assert!(check(
            &instance,
            &instance.root,
            instance.claim + Gf128::ONE,
            &instance.proof
        )
        .is_err());
        let mut root = instance.root;
        root[0] ^= 1;
        assert!(check(&instance, &root, instance.claim, &instance.proof).is_err());
    }

    #[test]
    fn every_proof_field_is_checked() {
        let instance = instance(16, 2);
        let accepts =
            |proof: &Proof| check(&instance, &instance.root, instance.claim, proof).is_ok();
        assert!(accepts(&instance.proof));
        let levels = instance.schedule.levels();
        assert!(levels >= 2, "the instance has a recursion level");

        for i in 0..instance.proof.nonces.len() {
            let mut proof = instance.proof.clone();
            proof.nonces[i] ^= 1;
            assert!(!accepts(&proof), "nonce {i}");
        }

        for i in 0..instance.proof.roots.len() {
            let mut proof = instance.proof.clone();
            proof.roots[i][5] ^= 1;
            assert!(!accepts(&proof), "root {i}");
        }
        for i in 0..instance.proof.rounds.len() {
            for part in 0..2 {
                let mut proof = instance.proof.clone();
                proof.rounds[i][part] += Gf128::ONE;
                assert!(!accepts(&proof), "round {i} part {part}");
            }
        }
        for i in 0..instance.proof.final_values.len() {
            let mut proof = instance.proof.clone();
            proof.final_values[i] += Gf128::ONE;
            assert!(!accepts(&proof), "final value {i}");
        }
        for level in 0..levels {
            let last_row = instance.proof.openings[level].rows.len() - 1;
            for pos in [0, last_row] {
                let mut proof = instance.proof.clone();
                proof.openings[level].rows[pos] += Gf128::ONE;
                assert!(!accepts(&proof), "row at level {level} pos {pos}");
            }
            if !instance.proof.openings[level].proof.is_empty() {
                let last_hash = instance.proof.openings[level].proof.len() - 1;
                for pos in [0, last_hash] {
                    let mut proof = instance.proof.clone();
                    proof.openings[level].proof[pos][0] ^= 1;
                    assert!(!accepts(&proof), "path at level {level} pos {pos}");
                }
            }
        }
        // Lengths.
        let mut proof = instance.proof.clone();
        proof.rounds.pop();
        assert!(!accepts(&proof));
        let mut proof = instance.proof.clone();
        proof.rounds.push([Gf128::ZERO; 2]);
        assert!(!accepts(&proof));
        let mut proof = instance.proof.clone();
        proof.final_values.push(Gf128::ZERO);
        assert!(!accepts(&proof));
        let mut proof = instance.proof.clone();
        proof.openings[0].rows.pop();
        assert!(!accepts(&proof));
        let mut proof = instance.proof.clone();
        proof.openings[0].proof.push([0; 32]);
        assert!(!accepts(&proof));
        let mut proof = instance.proof.clone();
        proof.roots.push([0; 32]);
        assert!(!accepts(&proof));
    }
}
