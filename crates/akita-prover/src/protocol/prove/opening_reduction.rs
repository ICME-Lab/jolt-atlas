use super::*;
use akita_transcript::ChallengeCodec;
use akita_types::GrindingReplay;
use jolt_poly::UnivariatePoly;
pub(crate) struct ProvedExtensionOpeningReduction<E: Field> {
    pub(crate) reduction: ExtensionOpeningReduction<E>,
    pub(crate) protocol_points: Vec<Vec<E>>,
}

/// Drive one aggregate EOR session; individual contributions stay inside the backend.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_extension_opening_reduction<F, E, B, C>(
    backend: &B,
    session: &B::ProofSessionHandle,
    context: &crate::backend::ProofContext,
    opening_batch: &OpeningClaimsLayout,
    group_inputs: &[crate::backend::EorGroupRequest<
        '_,
        E,
        B::CommitmentHandle,
        B::WitnessHandle,
    >],
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: u32,
    expected_openings: &[E],
) -> Result<ProvedExtensionOpeningReduction<E>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + Ring + Unreduced + AkitaSerialize + 'static,
    <F as Unreduced>::Wide: From<F>,
    E: ExtField<F>
        + Unreduced
        + Fold
        + MulBaseUnreduced<F>
        + AkitaSerialize
        + 'static
        + ChallengeCodec,
    B: crate::backend::OpaqueEorKernel<F, E>,
{
    if grinding.state_mut().is_masked() {
        return Err(AkitaError::InvalidInput(
            "extension opening reduction requires a clear channel".into(),
        ));
    }
    let (split_bits, width) = tensor_opening_split::<F, E>()?;
    let max_tail_vars = opening_batch
        .max_num_vars()
        .checked_sub(split_bits)
        .ok_or_else(|| {
            AkitaError::Internal(
                "eor maximum opening width is smaller than tensor split width".into(),
            )
        })?;
    let prepared = backend.prepare_eor(session, context, opening_batch, group_inputs)?;
    let num_claims = opening_batch.num_total_polynomials();
    if prepared.openings.len() != num_claims {
        return Err(AkitaError::Internal(
            "eor backend opening count differs from opening layout".into(),
        ));
    }
    if prepared.proof_partials.len()
        != width
            .checked_mul(num_claims)
            .ok_or_else(|| AkitaError::Internal("eor proof partial count overflow".into()))?
    {
        return Err(AkitaError::Internal(
            "eor backend proof partial count differs from tensor claim width".into(),
        ));
    }
    if prepared.openings != expected_openings {
        return Err(AkitaError::Internal(
            "eor backend openings differ from generated suffix claims".into(),
        ));
    }
    let prefix = akita_types::eor_prefix::<F, E, _>(
        grinding,
        opening_batch,
        &prepared.openings,
        prepared.proof_partials.clone(),
        level,
    )?;
    let eta = prefix.eta;
    let claim_coefficients = prefix.claim_coefficients;
    let (input_claim, mut session) =
        backend.begin_eor(prepared.handle, &eta, &claim_coefficients)?;
    // Reconstruct the aggregate input from scheduled public partials.
    let expected = prepared
        .proof_partials
        .chunks_exact(width)
        .zip(&claim_coefficients)
        .try_fold(E::zero(), |sum, (columns, coefficient)| {
            let rows = tensor_row_partials_from_columns::<F, E>(columns)?;
            Ok::<_, AkitaError>(
                sum + *coefficient * tensor_reduction_claim_from_rows::<F, E>(&rows, &eta)?,
            )
        })?;
    if input_claim != expected {
        return Err(AkitaError::Internal(
            "eor backend input claim differs from weighted public partials".into(),
        ));
    }
    let mut kernel = EorSumcheck::<F, E, B> {
        backend,
        session: &mut session,
        claim: input_claim,
        rounds: max_tail_vars,
        field: std::marker::PhantomData,
    };
    let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new(
        grinding,
        akita_params::SumcheckProtocol::ExtensionOpeningReduction,
        level,
        0,
    );
    let shape = akita_sumcheck::SumcheckShape::new(
        max_tail_vars,
        akita_params::EXTENSION_OPENING_REDUCTION_DEGREE,
    )?;
    let (rho, claim) = akita_sumcheck::prove_sumcheck::<F, E, _, _>(
        &mut kernel,
        &mut channel,
        shape,
        akita_types::EOR_SUMCHECK_INVOCATION,
    )?;
    let mut final_claims = backend.finish_eor(session)?;
    if final_claims.len() != num_claims
        || final_claims
            .iter()
            .zip(&claim_coefficients)
            .fold(E::zero(), |sum, (value, weight)| sum + *value * *weight)
            != claim
    {
        return Err(AkitaError::Internal(
            "eor backend final claims differ from sumcheck output".into(),
        ));
    }
    let mut final_factors = Vec::with_capacity(group_inputs.len());
    let mut protocol_points = Vec::with_capacity(group_inputs.len());
    for input in group_inputs {
        let tail = input
            .point
            .get(split_bits..)
            .ok_or_else(|| AkitaError::Internal("eor group point has no tensor tail".into()))?;
        let local = rho.get(..tail.len()).ok_or_else(|| {
            AkitaError::Internal("eor challenge point is shorter than group tensor tail".into())
        })?;
        let mut factor = tensor_equality_factor_eval_at_point::<F, E>(tail, &eta, local)?;
        for extra in rho.get(tail.len()..).ok_or_else(|| {
            AkitaError::Internal("eor challenge point has no extra-coordinate range".into())
        })? {
            factor *= E::one() - *extra;
        }
        let point = dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Inner),
            F,
            input.ring_dimension,
            |D| ring_subfield_packed_extension_opening_point::<F, E, D>(local.len(), local)
        )?;
        final_factors.push(factor);
        protocol_points.push(point);
    }
    akita_types::eor_final_claims::<F, E, _>(grinding, opening_batch, &mut final_claims, level)?;
    Ok(ProvedExtensionOpeningReduction {
        reduction: ExtensionOpeningReduction {
            final_claims,
            final_factors,
        },
        protocol_points,
    })
}

struct EorSumcheck<
    'a,
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueEorKernel<F, E>,
> {
    backend: &'a B,
    session: &'a mut B::EorSessionHandle,
    claim: E,
    rounds: usize,
    field: std::marker::PhantomData<F>,
}
impl<F: Field + CanonicalEncoding, E: Field, B: crate::backend::OpaqueEorKernel<F, E>>
    akita_sumcheck::SumcheckKernel<E> for EorSumcheck<'_, F, E, B>
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn degree_bound(&self) -> usize {
        akita_params::EXTENSION_OPENING_REDUCTION_DEGREE
    }
    fn input_claim(&self) -> E {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        self.backend.eor_round(self.session, round, claim)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        self.backend.bind_eor_round(self.session, round, challenge)
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        Ok(())
    }
}
