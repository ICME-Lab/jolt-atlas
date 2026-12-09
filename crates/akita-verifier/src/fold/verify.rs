use super::root::verify_root;
use super::suffix::{verify_suffix, SuffixVerifierState};
// Top-level batched verifier orchestration once a schedule is selected.

use akita_config::{transcript_instance_descriptor, CommitmentConfig};
use akita_error::AkitaError;
use akita_serialization::{AkitaSerialize, Valid};
use jolt_field::{CanonicalEncoding, ExtField, Field, PseudoMersenne, Ring};

use akita_params::{validate_schedule_ring_dims, BasisMode, CommittedGroupBatchProfile};
use akita_transcript::VerifierChannel;
use akita_types::setup_claims::transcript::bind_outer_statement;
use akita_types::{
    FpExtEncoding, GrindingReplay, GroupBatchStatement, OpeningClaims, PendingEof,
    PolynomialGroupClaims,
};

use crate::{AkitaVerifier, SetupPolicy};

impl<Cfg> AkitaVerifier<Cfg>
where
    Cfg: CommitmentConfig,
    Cfg::Field:
        Field + CanonicalEncoding + akita_serialization::AkitaSerialize + PseudoMersenne + Valid,
    Cfg::ExtField: FpExtEncoding<Cfg::Field> + ExtField<Cfg::Field> + Ring + AkitaSerialize + Valid,
{
    /// Verify one standalone Spongefish argument under `session`.
    ///
    /// This is [`Self::batched_verify_embedded`] on a fresh state for
    /// `session`, followed at once by the end-of-proof check.
    ///
    /// `SetupPolicy::Defer` exports direct setup evaluations in its accumulator.
    /// Every policy fully verifies ordinary and accumulated Stage 3 reductions.
    /// `SetupPolicy::Check` closes direct setup obligations and any inherited batch.
    /// Rejection, including at the end-of-proof check, preserves inherited and
    /// pending obligations. Advice may have been consulted.
    #[inline(never)]
    #[tracing::instrument(skip_all, name = "AkitaVerifier::batched_verify")]
    pub fn batched_verify(
        &self,
        proof: &[u8],
        session: &[u8],
        statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
        basis: BasisMode,
        mut setup_policy: SetupPolicy<'_, '_, Cfg::ExtField>,
    ) -> Result<(), AkitaError> {
        let mut state = akita_transcript::new_verifier_channel(session, proof);
        let pending_len = setup_policy.pending_len();
        let result = self
            .verify_on_state(&mut state, statement, basis, &mut setup_policy)
            .and_then(|pending| pending.check_eof(state));
        setup_policy.settle(pending_len, result.is_ok());
        result.map(|_accepted| ())
    }

    /// Verify Akita's messages inside the caller's transcript.
    ///
    /// Akita reads its messages from `state`'s argument string and squeezes
    /// its challenges from `state`'s sponge. It absorbs its own statement
    /// first: the protocol tag, the instance descriptor, each opened group's
    /// commitment digest, the opening points and the claimed values. The
    /// caller need not absorb any of these; it binds only what its own
    /// challenges depend on, and calls this at the point of the transcript
    /// where the prover called `batched_prove_embedded`. On any error the
    /// state is poisoned before this returns. On success the caller continues
    /// its own protocol and must pass the state to [`PendingEof::check_eof`]
    /// after its last message; only that call accepts the proof.
    ///
    /// `setup_policy` is as for [`Self::batched_verify`], except that it is
    /// settled when this returns, before the caller's end-of-proof check: a
    /// caller whose check then fails must discard the accumulator.
    ///
    /// # Errors
    ///
    /// Returns an error when the statement does not match the setup or the
    /// selected schedule, or when the proof is invalid.
    #[inline(never)]
    #[tracing::instrument(skip_all, name = "AkitaVerifier::batched_verify_embedded")]
    pub fn batched_verify_embedded(
        &self,
        state: &mut VerifierChannel<'_>,
        statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
        basis: BasisMode,
        mut setup_policy: SetupPolicy<'_, '_, Cfg::ExtField>,
    ) -> Result<PendingEof, AkitaError> {
        let pending_len = setup_policy.pending_len();
        let result = self.verify_on_state(state, statement, basis, &mut setup_policy);
        setup_policy.settle(pending_len, result.is_ok());
        result
    }

    /// Replay Akita's messages on `state`, poisoning it on any error.
    fn verify_on_state(
        &self,
        state: &mut VerifierChannel<'_>,
        statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
        basis: BasisMode,
        setup_policy: &mut SetupPolicy<'_, '_, Cfg::ExtField>,
    ) -> Result<PendingEof, AkitaError> {
        let result = (|| {
            if self.setup_mode == crate::SetupMode::Defer
                && matches!(setup_policy, SetupPolicy::Check(_))
            {
                return Err(AkitaError::InvalidSetup(
                    "deferred verifier material cannot close direct setup obligations".into(),
                ));
            }
            if let SetupPolicy::Check(Some(accumulator)) = setup_policy {
                if !accumulator.pending.is_empty() || accumulator.advice.is_some() {
                    return Err(AkitaError::InvalidInput(
                        "checked setup accumulator cannot contain pending claims or advice".into(),
                    ));
                }
            }
            if let Some(accumulator) = setup_policy.accumulator() {
                accumulator
                    .polynomial
                    .validate::<Cfg::Field, Cfg::ExtField>(self.setup.expanded())?;
            }
            let setup = &self.setup;
            let schedules = &self.schedules;
            let selection = statement.selection();
            let claims = statement.into_claims();
            claims.validate(setup.expanded().descriptor())?;
            let opening_batch = claims.committed_layout()?;
            let (final_group, precommitteds) = claims
                .groups()
                .split_last()
                .ok_or(AkitaError::InvalidProof)?;
            let final_descriptor = *final_group.commitment().profile();
            for group in claims.groups() {
                let committed = group.commitment();
                let descriptor = committed.profile();
                descriptor.validate_frozen_precommit(Cfg::decomposition().field_bits())?;
                let plan = descriptor.outer_compression_plan()?;
                if committed.commitment().rows().coeff_len() != plan.terminal_coefficients() {
                    return Err(AkitaError::InvalidInput(
                        "commitment length does not match its compression chain".to_string(),
                    ));
                }
            }
            let batch_profile = CommittedGroupBatchProfile {
                final_group: final_descriptor,
                precommitteds: precommitteds
                    .iter()
                    .map(|group| *group.commitment().profile())
                    .collect(),
            };
            batch_profile.validate(Cfg::decomposition().field_bits())?;
            let resolved = schedules.resolve_selection(selection)?;
            resolved.validate_opening_layout(&opening_batch)?;
            if resolved.profiles() != &batch_profile {
                return Err(AkitaError::InvalidInput(
                    "commitment profiles do not match the selected schedule row".to_string(),
                ));
            }
            let schedule = resolved.schedule();
            let batch_level = setup_policy
                .accumulator()
                .and_then(|a| a.batch.as_ref())
                .map(|(level, _)| *level);
            if batch_level.is_some_and(|level| level as usize >= schedule.num_fold_levels() - 1) {
                return Err(AkitaError::InvalidInput(
                    "setup batch target must be a nonterminal fold".into(),
                ));
            }
            let root_params = &schedule.root_fold().params;
            let expected_final_descriptor = akita_params::GroupCommitPhaseParams::try_from_params(
                final_descriptor.group,
                root_params,
            )?;
            if final_descriptor != expected_final_descriptor
                || root_params.precommitted_groups().len() != precommitteds.len()
                || root_params
                    .precommitted_groups()
                    .iter()
                    .zip(precommitteds)
                    .any(|(params, claims_group)| {
                        params.profile != *claims_group.commitment().profile()
                    })
            {
                return Err(AkitaError::InvalidInput(
                    "commitment profiles do not match the selected schedule's root fold"
                        .to_string(),
                ));
            }
            validate_schedule_ring_dims(schedule)?;
            if !self.admits(selection.row_digest) {
                return Err(AkitaError::InvalidSetup(
                    "selected schedule row does not fit this verifier's setup".to_string(),
                ));
            }
            let (grinding_plan, descriptor_bytes) =
                transcript_instance_descriptor::<Cfg::Field, Cfg>(
                    &setup.expanded().descriptor,
                    &opening_batch,
                    selection,
                    schedule,
                    basis,
                    batch_level,
                )?;
            akita_transcript::bind_instance(state, &descriptor_bytes)?;
            let mut grinding = akita_types::VerifierGrinding::new(state, &grinding_plan);
            if let Some((level, batch)) = setup_policy.accumulator().and_then(|a| a.batch.as_ref())
            {
                bind_outer_statement::<Cfg::Field, Cfg::ExtField, _>(
                    grinding.state_mut(),
                    *level,
                    batch,
                )?;
            }
            let raw_groups = claims
                .groups()
                .iter()
                .map(|group| {
                    PolynomialGroupClaims::new(
                        group.point().to_vec(),
                        group.evaluations().to_vec(),
                        *group.commitment(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let raw_claims = OpeningClaims::from_groups(raw_groups)?;
            let openings = raw_claims.flat_evaluations();
            let root = verify_root::<Cfg::Field, Cfg::ExtField, _>(
                setup,
                &mut grinding,
                &raw_claims,
                openings,
                &opening_batch,
                basis,
                root_params,
                schedule.recursive_folds.first(),
                &schedule.terminal,
                setup_policy,
            )?;
            verify_suffix::<Cfg::Field, Cfg::ExtField>(
                setup,
                &self.terminal_ntt,
                &mut grinding,
                schedule,
                SuffixVerifierState {
                    opening_point: root.challenges,
                    opening: root.opening,
                    witness: root.next_witness,
                    basis: BasisMode::Lagrange,
                    witness_len: schedule.root_fold().output_witness_len,
                    setup_prefix_opening: root.setup_prefix_opening,
                },
                setup_policy,
            )?;
            grinding.finish()
        })();
        if result.is_err() {
            let _ = akita_transcript::reject(state);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_types::{RingVec, RingView};
    use jolt_field::{Fp32, Zero};

    type F = Fp32<251>;
    const D: usize = 32;

    /// The D-free commitment read path validates the flat coefficient length
    /// against the schedule-derived ring dimension via `RingView::new` and
    /// returns an error (never panics) when the length is not a multiple of the
    /// ring dimension. This is the no-panic gate the verifier relies on before
    /// interpreting any ring-shaped commitment.
    #[test]
    fn flat_commitment_length_not_multiple_of_ring_dim_rejects() {
        // 33 coefficients is not a multiple of D = 32.
        let commitment = RingVec::from_coeffs(vec![F::zero(); D + 1]);
        let err = RingView::new(commitment.coeffs(), D)
            .expect_err("commitment length must be a multiple of the ring dimension");
        assert!(matches!(err, AkitaError::InvalidProof));

        // A well-formed buffer (2 * D) is accepted and yields the expected ring count.
        let well_formed = vec![F::zero(); 2 * D];
        let ok = RingView::new(&well_formed, D).expect("valid flat commitment");
        assert_eq!(ok.num_rings(), 2);
    }
}
