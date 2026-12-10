//! Ligerito for reduced MLE claims.
//!
//! The MLE ring switch derives one packed basis and target.
//! This module validates the prover input and runs the opening protocol.

use bincode::Options;
use field::F128;
use flock_core::challenger::Challenger;
use flock_core::field::F128 as FlockF128;
use flock_core::pcs::LOG_PACKING;
use flock_core::pcs::PcsParams;
use flock_core::pcs::ligerito::{
    LigeritoProof, LigeritoSecurityConfig, ProverConfig, SoundnessRegime, VerifierConfig,
    recursive_prover_with_basis, recursive_verifier_with_basis_succinct,
};
use transcript::{ProverState, VerifierState};

use crate::bridge::into_flock_f128s;
use crate::challenger::{ProverChallenger, VerifierChallenger};
use crate::{ConfigError, Pcs, ProveError, ProverData, Root, VerifyError};

const PROOF_HINT_LIMIT: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug)]
pub(crate) struct CheckedLigerito {
    prover_config: ProverConfig,
    verifier_config: VerifierConfig,
    final_log_n: usize,
    pow_schedule: Vec<(u32, u32)>,
}

impl CheckedLigerito {
    pub(crate) fn new(
        params: &PcsParams,
        security: &LigeritoSecurityConfig,
    ) -> Result<Self, ConfigError> {
        let log_n = params
            .m
            .checked_sub(LOG_PACKING)
            .ok_or(ConfigError::Invalid("m below packing width"))?;
        let (prover_config, verifier_config) = security
            .to_prover_verifier_configs()
            .map_err(|_| ConfigError::Invalid("prover config"))?;
        validate_pcs_verifier_prover(params, &prover_config, &verifier_config)?;
        let final_log_n = validate_verifier_config(&verifier_config, log_n, params.log_batch_size)?;
        let mut pow_schedule = Vec::new();
        for level in &security.levels {
            let bits = level.fold_grinding_bits as u32;
            // Both profiles keep positive grinding through every fold; tests cover all supported sizes.
            for round in 0..level.k_recursive {
                let native = bits - round as u32;
                let effective = match level.regime {
                    SoundnessRegime::Udr => bits,
                    SoundnessRegime::JohnsonOod => native,
                };
                pow_schedule.push((native, effective));
            }
            let query_bits = level.grinding_bits as u32;
            // Keep the native Flock config and call sequence. Only the
            // effective query difficulty is zero in the fold-only variant.
            let effective_query_bits =
                if cfg!(feature = "ligerito-fold-pow-only") && level.regime == SoundnessRegime::Udr {
                    0
                } else {
                    query_bits
                };
            pow_schedule.push((query_bits, effective_query_bits));
        }

        Ok(Self {
            prover_config,
            verifier_config,
            final_log_n,
            pow_schedule,
        })
    }

    pub(crate) fn prover_config(&self) -> &ProverConfig {
        &self.prover_config
    }

    pub(crate) fn verifier_config(&self) -> &VerifierConfig {
        &self.verifier_config
    }

    pub(crate) fn final_log_n(&self) -> usize {
        self.final_log_n
    }

    pub(crate) fn pow_schedule(&self) -> &[(u32, u32)] {
        &self.pow_schedule
    }
}

pub(crate) struct ReducedClaim {
    pub(crate) packed_basis: Vec<FlockF128>,
    pub(crate) packed_target: FlockF128,
}

pub(crate) struct ReducedProver<'a> {
    pcs: &'a Pcs,
    data: &'a ProverData,
    packed_witness: Vec<F128>,
}

impl<'a> ReducedProver<'a> {
    /// Validates the packed witness before transcript mutation.
    pub(crate) fn new(
        pcs: &'a Pcs,
        data: &'a ProverData,
        packed_witness: Vec<F128>,
    ) -> Result<Self, ProveError> {
        if packed_witness.len() != pcs.packed_len() {
            return Err(ProveError::PackedWitnessLengthMismatch);
        }
        validate_prover_data(pcs, data)?;
        Ok(Self {
            pcs,
            data,
            packed_witness,
        })
    }

    /// Returns the packed witness for sumcheck and the MLE ring switch.
    pub(crate) fn witness(&self) -> &[F128] {
        &self.packed_witness
    }

    /// Proves one reduced claim and writes the completed opening proof.
    #[tracing::instrument(name = "Prove Ligerito", skip_all)]
    pub(crate) fn prove(
        self,
        claim: ReducedClaim,
        transcript: &mut ProverState,
    ) -> Result<(), ProveError> {
        let ReducedClaim {
            packed_basis,
            packed_target,
        } = claim;
        let mut challenger =
            ProverChallenger::new_ligerito(transcript, packed_target, self.pcs.pow_schedule());
        let flock_data = self.data.flock_data();
        let ligerito = recursive_prover_with_basis(
            self.pcs.prover_config(),
            into_flock_f128s(self.packed_witness),
            packed_basis,
            packed_target,
            &flock_data.codeword,
            &flock_data.merkle_tree,
            &mut challenger,
        );
        // The succinct verifier samples final basis and batching challenges
        // after the recursive prover returns. Match those draws so protocols
        // following this opening start from the same transcript state.
        let config = self.pcs.prover_config();
        let queries = config.queries[config.recursive_steps];
        let basis_vars = queries.next_power_of_two().ilog2() as usize;
        let _ = challenger.sample_f128_vec(basis_vars);
        let _ = challenger.sample_f128();
        if challenger.failed() {
            return Err(ProveError::Internal);
        }

        write_opening_proof(&ligerito, transcript)
    }
}

pub(crate) fn validate_verifier_config(
    config: &VerifierConfig,
    log_n: usize,
    expected_initial_k: usize,
) -> Result<usize, ConfigError> {
    let r = config.recursive_steps;
    let level_count = r
        .checked_add(1)
        .ok_or(ConfigError::Invalid("recursive_steps overflow"))?;
    if r == 0 {
        return Err(ConfigError::Invalid("recursive_steps is zero"));
    }
    if config.recursive_ks.len() != r {
        return Err(ConfigError::Invalid("recursive_ks length"));
    }
    if config.recursive_log_msg_cols.len() != r {
        return Err(ConfigError::Invalid("recursive_log_msg_cols length"));
    }
    if config.log_inv_rates.len() != level_count {
        return Err(ConfigError::Invalid("log_inv_rates length"));
    }
    if config.queries.len() != level_count {
        return Err(ConfigError::Invalid("queries length"));
    }
    if config.grinding_bits.len() != level_count {
        return Err(ConfigError::Invalid("grinding_bits length"));
    }
    if config.fold_grinding_bits.len() != level_count {
        return Err(ConfigError::Invalid("fold_grinding_bits length"));
    }
    if config.ood_samples.len() != level_count {
        return Err(ConfigError::Invalid("ood_samples length"));
    }
    if config.initial_k != expected_initial_k {
        return Err(ConfigError::Invalid("initial_k mismatch"));
    }
    if config.initial_log_num_interleaved != config.initial_k {
        return Err(ConfigError::Invalid("initial_log_num_interleaved mismatch"));
    }
    if config.ood_samples[0] != 0 {
        return Err(ConfigError::Invalid("initial OOD belongs to commitment"));
    }
    if config.log_inv_rates.contains(&0) {
        return Err(ConfigError::Invalid("log_inv_rates contains zero"));
    }
    if config
        .grinding_bits
        .iter()
        .any(|&bits| u32::try_from(bits).is_err())
    {
        return Err(ConfigError::Invalid("grinding_bits exceeds u32"));
    }
    if config
        .fold_grinding_bits
        .iter()
        .any(|&bits| u32::try_from(bits).is_err())
    {
        return Err(ConfigError::Invalid("fold_grinding_bits exceeds u32"));
    }

    let mut remaining = log_n
        .checked_sub(config.initial_k)
        .ok_or(ConfigError::Invalid("initial_k exceeds log_n"))?;
    if config.initial_log_msg_cols != remaining {
        return Err(ConfigError::Invalid("initial_log_msg_cols mismatch"));
    }
    if checked_pow2(config.initial_k).is_none() {
        return Err(ConfigError::Invalid("initial_k exceeds platform width"));
    }
    if !valid_query_shape(remaining, config.log_inv_rates[0], config.queries[0]) {
        return Err(ConfigError::Invalid("queries[0]"));
    }

    for level in 0..r {
        let k = config.recursive_ks[level];
        if k == 0 {
            return Err(ConfigError::Invalid("recursive_ks contains zero"));
        }
        if checked_pow2(k).is_none() {
            return Err(ConfigError::Invalid("recursive_ks exceeds platform width"));
        }
        remaining = remaining
            .checked_sub(k)
            .ok_or(ConfigError::Invalid("recursive_ks exceed log_n"))?;
        if config.recursive_log_msg_cols[level] != remaining {
            return Err(ConfigError::Invalid("recursive_log_msg_cols mismatch"));
        }
        if !valid_query_shape(
            remaining,
            config.log_inv_rates[level + 1],
            config.queries[level + 1],
        ) {
            return Err(ConfigError::Invalid("queries"));
        }
    }

    if remaining > 32 {
        return Err(ConfigError::Invalid("final_log_n exceeds 32"));
    }
    if checked_pow2(remaining).is_none() {
        return Err(ConfigError::Invalid("final_log_n exceeds platform width"));
    }
    Ok(remaining)
}

pub(crate) fn validate_prover_data(pcs: &Pcs, data: &ProverData) -> Result<(), ProveError> {
    if !data.commitment().matches(pcs) {
        return Err(ProveError::ProverDataMismatch);
    }
    Ok(())
}

pub(crate) fn read_proof(
    pcs: &Pcs,
    commitment: &Root,
    transcript: &mut VerifierState<'_>,
) -> Result<LigeritoProof, VerifyError> {
    let proof = read_opening_proof(transcript)?;
    validate_ligerito_proof_shape(
        &proof,
        pcs.verifier_config(),
        pcs.final_log_n(),
        &commitment.0,
    )?;
    Ok(proof)
}

#[tracing::instrument(name = "Verify Ligerito", skip_all)]
pub(crate) fn verify_succinct<F>(
    pcs: &Pcs,
    commitment: &Root,
    proof: &LigeritoProof,
    log_n: usize,
    packed_target: FlockF128,
    evaluate_basis: F,
    transcript: &mut VerifierState<'_>,
) -> Result<(), VerifyError>
where
    F: Fn(&[FlockF128], usize) -> Vec<FlockF128>,
{
    let mut challenger =
        VerifierChallenger::new_ligerito(transcript, packed_target, pcs.pow_schedule());
    let valid = recursive_verifier_with_basis_succinct(
        pcs.verifier_config(),
        proof,
        log_n,
        packed_target,
        &commitment.0,
        evaluate_basis,
        &mut challenger,
    );
    if challenger.failed() {
        return Err(VerifyError::MalformedProof);
    }
    if !valid {
        return Err(VerifyError::VerificationFailed);
    }
    Ok(())
}

fn validate_pcs_verifier_prover(
    params: &PcsParams,
    prover: &ProverConfig,
    verifier: &VerifierConfig,
) -> Result<(), ConfigError> {
    let shared_fields_match = prover.log_inv_rates == verifier.log_inv_rates
        && prover.recursive_steps == verifier.recursive_steps
        && prover.initial_log_msg_cols == verifier.initial_log_msg_cols
        && prover.initial_log_num_interleaved == verifier.initial_log_num_interleaved
        && prover.initial_k == verifier.initial_k
        && prover.recursive_log_msg_cols == verifier.recursive_log_msg_cols
        && prover.recursive_ks == verifier.recursive_ks
        && prover.queries == verifier.queries
        && prover.grinding_bits == verifier.grinding_bits
        && prover.fold_grinding_bits == verifier.fold_grinding_bits
        && prover.ood_samples == verifier.ood_samples
        && prover.merkle_hash == verifier.merkle_hash;
    if !shared_fields_match {
        return Err(ConfigError::Invalid("prover and verifier differ"));
    }
    if verifier.log_inv_rates.first().copied() != Some(params.log_inv_rate) {
        return Err(ConfigError::Invalid("log_inv_rate mismatch"));
    }
    if verifier.merkle_hash != params.merkle_hash {
        return Err(ConfigError::Invalid("merkle_hash mismatch"));
    }
    Ok(())
}

fn checked_pow2(log: usize) -> Option<usize> {
    u32::try_from(log)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
}

fn valid_query_shape(log_columns: usize, log_rate: usize, queries: usize) -> bool {
    queries > 0
        && log_columns
            .checked_add(log_rate)
            .and_then(checked_pow2)
            .is_some_and(|block_len| queries <= block_len)
}

pub(crate) fn validate_ligerito_proof_shape(
    lig: &LigeritoProof,
    config: &VerifierConfig,
    final_log_n: usize,
    expected_root: &[u8; 32],
) -> Result<(), VerifyError> {
    if &lig.initial_root != expected_root {
        return Err(VerifyError::VerificationFailed);
    }

    let r = config.recursive_steps;
    if lig.recursive_roots.len() != r
        || lig.recursive_proofs.len() != r - 1
        || lig.grinding_nonces.len() != r + 1
    {
        return Err(VerifyError::VerificationFailed);
    }

    let expected_ood = config
        .ood_samples
        .iter()
        .skip(1)
        .try_fold(0usize, |sum, &count| sum.checked_add(count))
        .ok_or(VerifyError::Internal)?;
    let expected_fold_nonces = positive_fold_nonce_count(config)?;
    let initial_sumchecks = 1usize
        .checked_add(config.initial_k)
        .ok_or(VerifyError::Internal)?;
    let expected_sumchecks = config
        .recursive_ks
        .iter()
        .try_fold(initial_sumchecks, |sum, &k| sum.checked_add(k))
        .and_then(|sum| sum.checked_add(r))
        .and_then(|sum| sum.checked_add(expected_ood))
        .ok_or(VerifyError::Internal)?;
    if lig.ood_values.len() != expected_ood
        || lig.fold_grinding_nonces.len() != expected_fold_nonces
        || lig.sumcheck_transcript.len() != expected_sumchecks
    {
        return Err(VerifyError::VerificationFailed);
    }

    let initial_width = checked_pow2(config.initial_k).ok_or(VerifyError::Internal)?;
    if !rows_match(
        &lig.initial_proof.opened_rows,
        config.queries[0],
        initial_width,
    ) {
        return Err(VerifyError::VerificationFailed);
    }
    for (level, recursive) in lig.recursive_proofs.iter().enumerate() {
        let width = checked_pow2(config.recursive_ks[level]).ok_or(VerifyError::Internal)?;
        if !rows_match(&recursive.opened_rows, config.queries[level + 1], width) {
            return Err(VerifyError::VerificationFailed);
        }
    }

    let last_k = *config.recursive_ks.last().ok_or(VerifyError::Internal)?;
    let final_width = checked_pow2(last_k).ok_or(VerifyError::Internal)?;
    let final_yr_len = checked_pow2(final_log_n).ok_or(VerifyError::Internal)?;
    if !rows_match(&lig.final_proof.opened_rows, config.queries[r], final_width)
        || lig.final_proof.yr.len() != final_yr_len
    {
        return Err(VerifyError::VerificationFailed);
    }
    Ok(())
}

fn rows_match(rows: &[Vec<FlockF128>], expected_rows: usize, expected_width: usize) -> bool {
    rows.len() == expected_rows && rows.iter().all(|row| row.len() == expected_width)
}

fn positive_fold_nonce_count(config: &VerifierConfig) -> Result<usize, VerifyError> {
    let initial = config.initial_k.min(config.fold_grinding_bits[0]);
    config
        .recursive_ks
        .iter()
        .zip(config.fold_grinding_bits.iter().skip(1))
        .try_fold(initial, |sum, (&k, &bits)| sum.checked_add(k.min(bits)))
        .ok_or(VerifyError::Internal)
}

fn write_opening_proof(
    proof: &LigeritoProof,
    transcript: &mut ProverState,
) -> Result<(), ProveError> {
    let proof_bytes = proof_options()
        .serialize(proof)
        .map_err(map_serialization_error)?;
    transcript.hint_bytes(&proof_bytes);
    Ok(())
}

fn read_opening_proof(transcript: &mut VerifierState<'_>) -> Result<LigeritoProof, VerifyError> {
    let proof_bytes = transcript
        .hint_bytes(PROOF_HINT_LIMIT)
        .map_err(|_| VerifyError::MalformedProof)?;
    proof_options()
        .deserialize(&proof_bytes)
        .map_err(|_| VerifyError::MalformedProof)
}

fn map_serialization_error(error: bincode::Error) -> ProveError {
    if matches!(error.as_ref(), bincode::ErrorKind::SizeLimit) {
        ProveError::ProofTooLarge
    } else {
        ProveError::SerializationFailed
    }
}

fn proof_options() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(PROOF_HINT_LIMIT as u64)
        .reject_trailing_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CommitScheme, OpeningQuery, SecurityLevel, StatementBinding};
    use common::Shape;
    use flock_core::pcs::LOG_PACKING;
    use num_traits::ConstZero;
    use transcript::{NargSerialize, Proof, build_prover, build_verifier};

    #[test]
    fn proof_serialization_errors_are_specific() {
        assert_eq!(
            map_serialization_error(Box::new(bincode::ErrorKind::SizeLimit)),
            ProveError::ProofTooLarge
        );
        assert_eq!(
            map_serialization_error(Box::new(bincode::ErrorKind::Custom(
                "serialization failed".to_owned(),
            ))),
            ProveError::SerializationFailed
        );
    }

    #[test]
    fn opening_proof_reader_rejects_malformed_bytes() {
        let mut prover = build_prover(b"pcs-protocol-test", b"malformed-proof");
        prover.hint_bytes(&[0xff]);
        let proof = prover.finish();
        let mut verifier = build_verifier(b"pcs-protocol-test", b"malformed-proof", &proof);

        assert_eq!(
            read_opening_proof(&mut verifier),
            Err(VerifyError::MalformedProof)
        );
    }

    #[test]
    fn opening_proof_reader_rejects_an_oversized_hint() {
        let oversized = u32::try_from(PROOF_HINT_LIMIT + 1).unwrap();
        let mut hints = Vec::new();
        oversized.serialize_into_narg(&mut hints);
        let proof = Proof {
            narg_string: Vec::new(),
            hints,
        };
        let mut verifier = build_verifier(b"pcs-protocol-test", b"oversized-proof", &proof);

        assert_eq!(
            read_opening_proof(&mut verifier),
            Err(VerifyError::MalformedProof)
        );
    }

    fn registered_config() -> (VerifierConfig, usize, usize) {
        let shape = Shape::new(7, 15).unwrap();
        let pcs = Pcs::new(&shape, SecurityLevel::Bits100).unwrap();
        let config = pcs.verifier_config().clone();
        (
            config,
            pcs.params().m - LOG_PACKING,
            pcs.params().log_batch_size,
        )
    }

    #[test]
    fn registered_verifier_config_passes_local_validation() {
        let (config, log_n, initial_k) = registered_config();
        assert!(validate_verifier_config(&config, log_n, initial_k).is_ok());
    }

    #[test]
    fn config_validation_rejects_invalid_shapes_and_values() {
        let (valid, log_n, initial_k) = registered_config();

        let mut config = valid.clone();
        config.log_inv_rates.pop();
        assert_eq!(
            validate_verifier_config(&config, log_n, initial_k),
            Err(ConfigError::Invalid("log_inv_rates length"))
        );

        let mut config = valid.clone();
        config.log_inv_rates[0] = 0;
        assert_eq!(
            validate_verifier_config(&config, log_n, initial_k),
            Err(ConfigError::Invalid("log_inv_rates contains zero"))
        );

        let mut config = valid.clone();
        config.queries[0] = 0;
        assert_eq!(
            validate_verifier_config(&config, log_n, initial_k),
            Err(ConfigError::Invalid("queries[0]"))
        );

        let mut config = valid.clone();
        config.recursive_ks[0] = 0;
        assert_eq!(
            validate_verifier_config(&config, log_n, initial_k),
            Err(ConfigError::Invalid("recursive_ks contains zero"))
        );

        let mut config = valid;
        config.queries[0] = usize::MAX;
        assert_eq!(
            validate_verifier_config(&config, log_n, initial_k),
            Err(ConfigError::Invalid("queries[0]"))
        );
    }

    #[test]
    fn checked_pow2_and_rows_match_reject_bad_shapes() {
        assert_eq!(checked_pow2(0), Some(1));
        assert_eq!(checked_pow2(3), Some(8));
        assert_eq!(checked_pow2(usize::BITS as usize), None);

        let zero = FlockF128::ZERO;
        assert!(rows_match(&[vec![zero; 4], vec![zero; 4]], 2, 4));
        assert!(!rows_match(&[vec![zero; 4]], 2, 4));
        assert!(!rows_match(&[vec![zero; 3], vec![zero; 4]], 2, 4));
    }

    #[test]
    fn proof_shape_validation_rejects_prover_supplied_dimension_mismatches() {
        const SESSION: &[u8] = b"pcs-proof-shape-test";
        const INSTANCE: &[u8] = b"zero-polynomial";
        let shape = Shape::new(7, 15).unwrap();
        let pcs = Pcs::new(&shape, SecurityLevel::Bits100).unwrap();
        let packed_witness = vec![F128::ZERO; pcs.packed_len()];
        let mut prover = build_prover(SESSION, INSTANCE);
        let (commitment, data) = pcs.commit(&packed_witness, &mut prover).unwrap();
        let query = OpeningQuery::Mle {
            point: vec![F128::from(2u64); 22],
            target: F128::ZERO,
        };
        pcs.prove_lin(
            &data,
            packed_witness,
            &query,
            StatementBinding::Bind,
            &mut prover,
        )
        .unwrap();
        let transcript_proof = prover.finish();
        let mut verifier = build_verifier(SESSION, INSTANCE, &transcript_proof);
        let valid = read_opening_proof(&mut verifier).unwrap();
        assert_eq!(
            validate_ligerito_proof_shape(
                &valid,
                pcs.verifier_config(),
                pcs.final_log_n(),
                &commitment.0,
            ),
            Ok(())
        );

        type ProofMutation = fn(&mut LigeritoProof);
        let mutations: [(&str, ProofMutation); 3] = [
            ("recursive-root count", |proof| {
                proof.recursive_roots.pop();
            }),
            ("opened-row width", |proof| {
                proof.initial_proof.opened_rows[0].pop();
            }),
            ("unexpected OOD value", |proof| {
                proof.ood_values.push(FlockF128::ZERO);
            }),
        ];

        for (case, mutate) in mutations {
            let mut proof = valid.clone();
            mutate(&mut proof);
            assert_eq!(
                validate_ligerito_proof_shape(
                    &proof,
                    pcs.verifier_config(),
                    pcs.final_log_n(),
                    &commitment.0,
                ),
                Err(VerifyError::VerificationFailed),
                "{case}",
            );
        }
    }
}
