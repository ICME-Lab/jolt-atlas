use super::*;
use akita_transcript::ChallengeCodec;
use akita_types::GrindingReplay;
use jolt_poly::UnivariatePoly;

struct Stage1EqSumcheck<
    'a,
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueStage1Kernel<F, E>,
> {
    backend: &'a B,
    session: &'a mut B::Stage1SessionHandle,
    step: crate::backend::Stage1Step,
    equality_point: &'a [E],
    claim: E,
    degree: usize,
    next_round: usize,
    field: std::marker::PhantomData<F>,
}

impl<F: Field + CanonicalEncoding, E: Field, B: crate::backend::OpaqueStage1Kernel<F, E>>
    akita_sumcheck::EqFactoredSumcheckKernel<E> for Stage1EqSumcheck<'_, F, E, B>
{
    fn num_rounds(&self) -> usize {
        self.equality_point.len()
    }
    fn degree_bound(&self) -> usize {
        self.degree
    }
    fn input_claim(&self) -> E {
        self.claim
    }
    fn current_tau(&self) -> E {
        self.equality_point[self.next_round]
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<jolt_poly::OmittedConstantPoly<E>, AkitaError> {
        if round != self.next_round {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored round index differs from adapter state".into(),
            ));
        }
        let polynomial =
            self.backend
                .stage1_round_polynomial(self.session, self.step, round, claim)?;
        let crate::backend::Stage1RoundPolynomial::EqFactored(polynomial) = polynomial else {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored backend returned a standard polynomial".into(),
            ));
        };
        if polynomial.degree() != self.degree {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored polynomial degree differs from plan".into(),
            ));
        }
        Ok(polynomial)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        if round != self.next_round {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored bind round differs from adapter state".into(),
            ));
        }
        self.backend
            .bind_stage1_challenge(self.session, self.step, round, challenge)?;
        self.next_round += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.next_round != self.equality_point.len() {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored sumcheck finished before all rounds were bound".into(),
            ));
        }
        Ok(())
    }
}

struct Stage1StandardSumcheck<
    'a,
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueStage1Kernel<F, E>,
> {
    backend: &'a B,
    session: &'a mut B::Stage1SessionHandle,
    step: crate::backend::Stage1Step,
    claim: E,
    rounds: usize,
    degree: usize,
    next_round: usize,
    field: std::marker::PhantomData<F>,
}

impl<F: Field + CanonicalEncoding, E: Field, B: crate::backend::OpaqueStage1Kernel<F, E>>
    akita_sumcheck::SumcheckKernel<E> for Stage1StandardSumcheck<'_, F, E, B>
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn degree_bound(&self) -> usize {
        self.degree
    }
    fn input_claim(&self) -> E {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        if round != self.next_round {
            return Err(AkitaError::Internal(
                "stage 1 standard round index differs from adapter state".into(),
            ));
        }
        let polynomial =
            self.backend
                .stage1_round_polynomial(self.session, self.step, round, claim)?;
        let crate::backend::Stage1RoundPolynomial::Standard(polynomial) = polynomial else {
            return Err(AkitaError::Internal(
                "stage 1 standard backend returned an equality-factored polynomial".into(),
            ));
        };
        if polynomial.coefficients().len() != self.degree + 1 {
            return Err(AkitaError::Internal(
                "stage 1 standard polynomial coefficient count differs from plan".into(),
            ));
        }
        Ok(polynomial)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        if round != self.next_round {
            return Err(AkitaError::Internal(
                "stage 1 standard bind round differs from adapter state".into(),
            ));
        }
        self.backend
            .bind_stage1_challenge(self.session, self.step, round, challenge)?;
        self.next_round += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.next_round != self.rounds {
            return Err(AkitaError::Internal(
                "stage 1 standard sumcheck finished before all rounds were bound".into(),
            ));
        }
        Ok(())
    }
}

pub(super) fn prove_stage1<F, E, B, C>(
    ctx: &crate::backend::OperationCtx<'_, F, B>,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: u32,
    rs: &mut RingSwitchOutput<E, B::RelationHandle>,
    lp: &CommittedGroupParams,
    plan: &RelationRangeImagePlan,
) -> Result<Stage1ProveOutput<E>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + Send + Sync + 'static,
    E: ExtField<F>
        + Unreduced
        + Fold
        + Ring
        + AkitaSerialize
        + Send
        + Sync
        + 'static
        + ChallengeCodec,
    B: crate::backend::OpaqueStage1Kernel<F, E>,
{
    let _sumcheck_span = tracing::info_span!("stage1_sumcheck").entered();
    let domain = plan.digit_witness_domain();
    if plan.relation_address_geometry() != rs.relation_address_geometry
        || domain.live_len() != rs.witness_len
        || plan.digit_range_plan().basis() != rs.b
    {
        return Err(AkitaError::Internal(
            "ring-switch output disagrees with the relation/range-image plan".into(),
        ));
    }
    let digit_range_equality_col_bits = rs
        .tau0
        .len()
        .checked_sub(rs.digit_range_equality_low_variable_count)
        .ok_or_else(|| AkitaError::Internal("digit-range equality width overflow".into()))?;
    let equality_point = DigitRangeEqualityPoint::from_column_then_ring_challenges(
        &rs.tau0,
        digit_range_equality_col_bits,
        rs.digit_range_equality_low_variable_count,
    )?;
    let physical_plan = PhysicalResponsePlan::new(lp, plan)?;
    if physical_plan.is_some()
        && akita_transcript::PrivateProofChannel::is_masked(grinding.state_mut())
    {
        return Err(AkitaError::InvalidInput(
            "physical L2 norm requires a clear channel".into(),
        ));
    }
    let mut equality_coordinates = equality_point.clone().into_coordinates();
    let stage1_plan = crate::backend::ValidatedStage1Plan::new(
        plan.digit_range_plan(),
        domain,
        equality_point,
        physical_plan.clone(),
        rs.witness_len,
    );
    let mut session_handle = crate::backend::OpaqueStage1Kernel::begin_stage1(
        ctx.backend(),
        &rs.relation_handle,
        &stage1_plan,
    )?;
    let product_count = plan.digit_range_plan().product_stage_arities().len();
    let rounds = domain.num_vars();
    let mut claim = E::zero();
    for stage_index in 0..product_count {
        let shape = plan
            .digit_range_plan()
            .stage_shape(rounds, stage_index)
            .ok_or_else(|| AkitaError::Internal("stage 1 product stage shape is missing".into()))?;
        let step = crate::backend::Stage1Step::Product(stage_index);
        let stage = u32::try_from(stage_index)
            .map_err(|_| AkitaError::Internal("stage 1 product stage index exceeds u32".into()))?;
        let mut kernel = Stage1EqSumcheck {
            backend: ctx.backend(),
            session: &mut session_handle,
            step,
            equality_point: &equality_coordinates,
            claim,
            degree: shape.sumcheck_proof.1,
            next_round: 0,
            field: std::marker::PhantomData,
        };
        let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new(
            grinding,
            akita_params::SumcheckProtocol::Stage1,
            level,
            stage,
        );
        let (challenges, _output_claim) = akita_sumcheck::prove_eq_factored_sumcheck::<F, E, _, _>(
            &mut kernel,
            &mut channel,
            akita_sumcheck::SumcheckShape::new(rounds, shape.sumcheck_proof.1)?,
            0,
        )?;
        let crate::backend::Stage1PublicTransition::ProductChildClaims(mut child_claims) =
            crate::backend::OpaqueStage1Kernel::stage1_public_transition(
                ctx.backend(),
                &mut session_handle,
                step,
            )?
        else {
            return Err(AkitaError::Internal(
                "stage 1 product transition did not return child claims".into(),
            ));
        };
        if child_claims.len() != shape.child_claims {
            return Err(AkitaError::Internal(
                "stage 1 product child claim count differs from stage shape".into(),
            ));
        }
        akita_types::stage1_child_claims::<F, E, _>(grinding, level, stage, &mut child_claims)?;
        let gamma = grinding.grinded_ext_challenge::<E>(
            akita_params::GrindingSite::Stage1InterstageBatch { level, stage },
        )?;
        let weights = plan
            .digit_range_plan()
            .interstage_batch_weights(gamma, child_claims.len());
        claim = plan
            .digit_range_plan()
            .batch_claims(&weights, &child_claims)?;
        crate::backend::OpaqueStage1Kernel::bind_stage1_batch_challenge(
            ctx.backend(),
            &mut session_handle,
            crate::backend::Stage1Transition::ProductBatch(stage_index),
            gamma,
        )?;
        equality_coordinates = challenges;
    }

    let final_point;
    let (range_image_evaluation, norm_proof) = if physical_plan.is_some() {
        let step = crate::backend::Stage1Step::FusedRangeNorm;
        let crate::backend::Stage1PublicTransition::PhysicalL2Claims {
            response_l2_sq,
            mut subclaims,
        } = crate::backend::OpaqueStage1Kernel::stage1_public_transition(
            ctx.backend(),
            &mut session_handle,
            step,
        )?
        else {
            return Err(AkitaError::Internal(
                "stage 1 fused range-norm transition did not return physical L2 claims".into(),
            ));
        };
        let physical = physical_plan.as_ref().ok_or_else(|| {
            AkitaError::Internal("stage 1 fused range-norm execution has no physical plan".into())
        })?;
        if subclaims.len()
            != physical.shape().subclaim_count().ok_or_else(|| {
                AkitaError::Internal("stage 1 physical L2 subclaim count overflow".into())
            })?
        {
            return Err(AkitaError::Internal(
                "stage 1 physical L2 subclaim count differs from plan".into(),
            ));
        }
        akita_types::l2_prefix::<F, E, _>(grinding, level, response_l2_sq, &mut subclaims)?;
        let norm_claim = if subclaims.is_empty() {
            E::from_u128(response_l2_sq)
        } else {
            let gamma = grinding.grinded_ext_challenge::<E>(
                akita_params::GrindingSite::L2SubclaimBatch { level },
            )?;
            crate::backend::OpaqueStage1Kernel::bind_stage1_batch_challenge(
                ctx.backend(),
                &mut session_handle,
                crate::backend::Stage1Transition::L2SubclaimBatch,
                gamma,
            )?;
            let mut power = E::one();
            subclaims.iter().fold(E::zero(), |sum, &subclaim| {
                let next = sum + power * subclaim;
                power *= gamma;
                next
            })
        };
        let merge = grinding
            .grinded_ext_challenge::<E>(akita_params::GrindingSite::L2NormMerge { level })?;
        crate::backend::OpaqueStage1Kernel::bind_stage1_batch_challenge(
            ctx.backend(),
            &mut session_handle,
            crate::backend::Stage1Transition::RangeNormMerge,
            merge,
        )?;
        claim += merge * norm_claim;
        let mut kernel = Stage1StandardSumcheck {
            backend: ctx.backend(),
            session: &mut session_handle,
            step,
            claim,
            rounds,
            degree: plan.digit_range_plan().leaf_degree() + 1,
            next_round: 0,
            field: std::marker::PhantomData,
        };
        let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new(
            grinding,
            akita_params::SumcheckProtocol::PhysicalL2,
            level,
            0,
        );
        let (point, output_claim) = akita_sumcheck::prove_sumcheck::<F, E, _, _>(
            &mut kernel,
            &mut channel,
            akita_sumcheck::SumcheckShape::new(rounds, plan.digit_range_plan().leaf_degree() + 1)?,
            0,
        )?;
        claim = output_claim;
        final_point = point;
        let crate::backend::Stage1PublicTransition::Final {
            range_image_evaluation,
            mut virtual_evaluations,
        } = crate::backend::OpaqueStage1Kernel::stage1_public_transition(
            ctx.backend(),
            &mut session_handle,
            step,
        )?
        else {
            return Err(AkitaError::Internal(
                "stage 1 fused range-norm transition did not return final evaluations".into(),
            ));
        };
        if virtual_evaluations.len() != physical.shape().virtual_evaluation_count() {
            return Err(AkitaError::Internal(
                "stage 1 physical L2 virtual evaluation count differs from plan".into(),
            ));
        }
        akita_types::l2_virtual_evaluations::<F, E, _>(grinding, level, &mut virtual_evaluations)?;
        (
            range_image_evaluation,
            Some((response_l2_sq, virtual_evaluations)),
        )
    } else {
        let step = crate::backend::Stage1Step::RangeLeaf;
        let stage = u32::try_from(product_count)
            .map_err(|_| AkitaError::Internal("stage 1 leaf stage index exceeds u32".into()))?;
        let mut kernel = Stage1EqSumcheck {
            backend: ctx.backend(),
            session: &mut session_handle,
            step,
            equality_point: &equality_coordinates,
            claim,
            degree: plan.digit_range_plan().leaf_degree(),
            next_round: 0,
            field: std::marker::PhantomData,
        };
        let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new(
            grinding,
            akita_params::SumcheckProtocol::Stage1,
            level,
            stage,
        );
        let (point, output_claim) = akita_sumcheck::prove_eq_factored_sumcheck::<F, E, _, _>(
            &mut kernel,
            &mut channel,
            akita_sumcheck::SumcheckShape::new(rounds, plan.digit_range_plan().leaf_degree())?,
            0,
        )?;
        claim = output_claim;
        final_point = point;
        let crate::backend::Stage1PublicTransition::Final {
            range_image_evaluation,
            virtual_evaluations,
        } = crate::backend::OpaqueStage1Kernel::stage1_public_transition(
            ctx.backend(),
            &mut session_handle,
            step,
        )?
        else {
            return Err(AkitaError::Internal(
                "stage 1 range-leaf transition did not return final evaluations".into(),
            ));
        };
        if !virtual_evaluations.is_empty() {
            return Err(AkitaError::Internal(
                "stage 1 range-leaf transition returned physical L2 virtual evaluations".into(),
            ));
        }
        (range_image_evaluation, None)
    };
    let final_claims =
        crate::backend::OpaqueStage1Kernel::finish_stage1(ctx.backend(), session_handle)?;
    if final_claims.final_claim() != claim || final_claims.point() != final_point {
        return Err(AkitaError::Internal(
            "stage 1 backend final claim or point differs from sumcheck output".into(),
        ));
    }
    let stage1_point = final_claims.point().to_vec();
    akita_types::stage1_range_image::<F, E, _>(
        grinding,
        level,
        u32::try_from(product_count).map_err(|_| {
            AkitaError::Internal("stage 1 range-image stage index exceeds u32".into())
        })?,
        range_image_evaluation,
    )?;
    let physical_l2 = match physical_plan {
        Some(physical_plan) => {
            let (response_l2_sq, virtual_evaluations) = norm_proof.as_ref().ok_or_else(|| {
                AkitaError::Internal("stage 1 physical L2 replay has no norm proof".into())
            })?;
            let InnerCommitSecurityRoute::L2 {
                response_l2_sq_cap, ..
            } = lp.inner().matrix.security_route()
            else {
                return Err(AkitaError::Internal(
                    "physical L2 plan disagrees with the A security route".into(),
                ));
            };
            if *response_l2_sq > response_l2_sq_cap {
                return Err(AkitaError::InvalidInput(
                    "folded response exceeds the scheduled L2 cap".into(),
                ));
            }
            Some(PhysicalL2ProverReplay {
                plan: physical_plan,
                point: stage1_point.clone(),
                virtual_evaluations: virtual_evaluations.clone(),
                batching: Vec::new(),
                claim: E::zero(),
            })
        }
        None => {
            if norm_proof.is_some() {
                return Err(AkitaError::Internal(
                    "L-infinity route produced an L2 norm proof".into(),
                ));
            }
            None
        }
    };
    Ok(Stage1ProveOutput {
        point: stage1_point,
        range_image_evaluation,
        physical_l2,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prove_stage2<F, E, B, C>(
    ctx: &crate::backend::OperationCtx<'_, F, B>,
    level: usize,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    batching_coeff: E,
    rs: RingSwitchOutput<E, B::RelationHandle>,
    stage1_point: &[E],
    range_image_evaluation: E,
    relation_claim: E,
    binary_batching: E,
    physical_l2: Option<PhysicalL2ProverReplay<E>>,
    linear_terms: Stage2OpeningDescription<'_, E>,
    trace_opening_claim: E,
    plan: &RelationRangeImagePlan,
    relation: crate::backend::RelationWeightRequest<'_, F, E>,
    direct_setup_batch: Option<&akita_types::setup_claims::SetupBatchStatement<E>>,
) -> Result<Stage2ProveOutput<E>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    E: ExtField<F> + Unreduced + Fold + Ring + AkitaSerialize + ChallengeCodec,
    B: crate::backend::OpaqueStage2Kernel<F, E>,
{
    let _sumcheck_span = tracing::info_span!("stage2_sumcheck").entered();
    let domain = plan.digit_witness_domain();
    let geometry = rs.relation_address_geometry;
    let live_relation_lane_count = geometry.live_relation_lane_count();
    let relation_lane_variable_count = geometry.relation_lane_variable_count();
    let relation_coefficient_variable_count = geometry.relation_coefficient_variable_count();
    if plan.relation_address_geometry() != geometry
        || domain.live_len() != rs.witness_len
        || plan.digit_range_plan().basis() != rs.b
    {
        return Err(AkitaError::Internal(
            "ring-switch output disagrees with the relation/range-image plan".into(),
        ));
    }
    let domain_len = domain.domain_len();
    let physical_l2_claim = physical_l2.as_ref().map_or_else(E::zero, |norm| norm.claim);
    let relation_plan = crate::backend::ValidatedRelationSessionPlan::new(
        batching_coeff,
        stage1_point,
        range_image_evaluation,
        plan.digit_range_plan().basis(),
        relation,
        live_relation_lane_count,
        relation_lane_variable_count,
        relation_coefficient_variable_count,
        relation_claim,
        physical_l2_claim,
        linear_terms,
        trace_opening_claim,
        domain_len,
        domain.live_len(),
        physical_l2
            .as_ref()
            .map(|norm| crate::backend::PhysicalL2WeightRequest {
                plan: &norm.plan,
                point: &norm.point,
                batching: &norm.batching,
            }),
        binary_batching,
    );
    let mut session_handle = crate::backend::OpaqueStage2Kernel::begin_stage2(
        ctx.backend(),
        rs.relation_handle,
        relation_plan,
    )?;
    let level =
        u32::try_from(level).map_err(|_| AkitaError::Internal("fold level exceeds u32".into()))?;
    let claim =
        crate::backend::OpaqueStage2Kernel::stage2_input_claim(ctx.backend(), &session_handle)?;
    let num_rounds =
        crate::backend::OpaqueStage2Kernel::stage2_num_rounds(ctx.backend(), &session_handle)?;
    if num_rounds != domain.num_vars()
        || claim
            != batching_coeff * range_image_evaluation
                + relation_claim
                + trace_opening_claim
                + physical_l2_claim
    {
        return Err(AkitaError::Internal(
            "stage 2 backend round count or input claim differs from relation plan".into(),
        ));
    }
    let mut kernel = Stage2Sumcheck::<F, E, B> {
        backend: ctx.backend(),
        session: &mut session_handle,
        claim,
        rounds: num_rounds,
        field: std::marker::PhantomData,
    };
    let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new(
        grinding,
        akita_params::SumcheckProtocol::Stage2,
        level,
        0,
    );
    let (sumcheck_challenges, claim) = akita_sumcheck::prove_sumcheck::<F, E, _, _>(
        &mut kernel,
        &mut channel,
        akita_sumcheck::SumcheckShape::new(num_rounds, 3)?,
        0,
    )?;
    let final_output =
        crate::backend::OpaqueStage2Kernel::finish_stage2(ctx.backend(), session_handle)?;
    if claim != final_output.final_claim() {
        return Err(AkitaError::Internal(
            "stage 2 backend final claim differs from sumcheck output".into(),
        ));
    }
    let witness_evaluation = final_output.witness_evaluation();
    akita_types::stage2_w_eval::<F, E, _>(grinding, level, witness_evaluation)?;
    if let Some(inherited) = direct_setup_batch {
        // The inherited statement was bound before the opening transcript.
        // Direct verification checks it separately from this fold's setup value.
        akita_types::setup_claims::transcript::batch_coefficients::<F, E, _>(
            grinding,
            level,
            inherited.claims().len(),
        )?;
    }
    Ok(Stage2ProveOutput {
        challenges: sumcheck_challenges,
        witness_evaluation,
    })
}

/// Bind the singleton or accumulated input to an offloaded Stage 3 sumcheck.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prepare_stage3_session<F, E, B, C>(
    backend: &B,
    session: &B::ProofSessionHandle,
    level: u32,
    expanded: &akita_types::AkitaSetupDescriptor,
    prefix_slots: &SetupPrefixProverRegistry<F, B::CommitmentHandle>,
    lp: &CommittedGroupParams,
    next_level_params: &CommittedGroupParams,
    instance: &RingRelationInstance<F>,
    tau1: &[E],
    alpha: E,
    sumcheck_challenges: &[E],
    relation_address_geometry: akita_params::RelationAddressGeometry,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    inherited: Option<&akita_types::setup_claims::SetupBatchStatement<E>>,
) -> Result<(E, B::Stage3SessionHandle, usize), AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: FpExtEncoding<F>
        + Ring
        + ExtField<F>
        + AkitaSerialize
        + jolt_field::Unreduced
        + jolt_field::MulBaseUnreduced<F>
        + ChallengeCodec,
    B: crate::backend::OpaqueStage3Kernel<F, E> + crate::backend::ProverHandleFamily<F, E>,
{
    let id = next_level_params
        .setup_prefix()
        .and_then(|group| group.slot_id())
        .ok_or_else(|| AkitaError::Internal("Stage 3 requires a setup prefix".into()))?;
    let slot = prefix_slots
        .get(&id)
        .ok_or_else(|| AkitaError::InvalidSetup("planned setup prefix is missing".into()))?;
    let prefix_len = slot.public.id.n_prefix()?;
    if slot.public.id != id || prefix_len > expanded.num_field_elements {
        return Err(AkitaError::InvalidSetup(
            "invalid Stage 3 setup prefix".into(),
        ));
    }
    let mut batch_statement = None;
    let (claim, mut stage3, rounds) = 'prepare: {
        if let Some(inherited) = inherited {
            let (statement, prepared) =
                backend.prepare_setup_batch(crate::backend::SetupBatchRequest {
                    session,
                    level,
                    inherited,
                    parameters: lp,
                    relation: instance,
                    tau1,
                    alpha,
                    stage2_challenges: sumcheck_challenges,
                    address_geometry: relation_address_geometry,
                })?;
            akita_types::setup_claims::transcript::bind_outer_prefix(
                &statement,
                &slot.public,
                next_level_params,
                grinding,
                level,
            )?;
            let outer = statement
                .claims()
                .last()
                .ok_or(AkitaError::InvalidProof)?
                .value();
            let rounds = statement.polynomial().num_variables();
            batch_statement = Some(statement);
            break 'prepare (outer, prepared, rounds);
        }
        let (claim, prepared) = backend.begin_stage3(crate::backend::Stage3Request {
            session,
            level,
            prefix: &slot.public.id,
            parameters: lp,
            next_parameters: next_level_params,
            relation: instance,
            tau1,
            alpha,
            stage2_challenges: sumcheck_challenges,
            address_geometry: relation_address_geometry,
        })?;
        let mut encoded_slot = Vec::new();
        slot.public
            .id
            .serialize_compressed(&mut encoded_slot)
            .map_err(|error| {
                AkitaError::Internal(format!("setup-prefix slot serialization failed: {error}"))
            })?;
        akita_types::stage3_public_slot(grinding, level, &encoded_slot)?;
        (claim, prepared, prefix_len.trailing_zeros() as usize)
    };
    akita_types::stage3_claim::<F, E, _>(grinding, level, claim)?;
    if let Some(statement) = batch_statement {
        use akita_types::setup_claims::transcript;
        transcript::bind_outer_statement::<F, E, _>(grinding.state_mut(), level, &statement)?;
        let coefficients =
            transcript::batch_coefficients::<F, E, _>(grinding, level, statement.claims().len())?;
        let claim = backend.bind_setup_batch(&mut stage3, &statement, &coefficients)?;
        return Ok((claim, stage3, rounds));
    }
    Ok((claim, stage3, rounds))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prove_stage3<F, E, B, C>(
    backend: &B,
    session: &B::ProofSessionHandle,
    level: usize,
    setup_contribution_mode: SetupContributionMode,
    expanded: &akita_types::AkitaSetupDescriptor,
    prefix_slots: &SetupPrefixProverRegistry<F, B::CommitmentHandle>,
    lp: &CommittedGroupParams,
    next_level_params: Option<&CommittedGroupParams>,
    instance: &RingRelationInstance<F>,
    tau1: &[E],
    alpha: E,
    sumcheck_challenges: &[E],
    relation_address_geometry: akita_params::RelationAddressGeometry,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    inherited: Option<&akita_types::setup_claims::SetupBatchStatement<E>>,
) -> Result<Option<Stage3ProveOutput<E>>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    E: FpExtEncoding<F>
        + ChallengeCodec
        + Ring
        + ExtField<F>
        + AkitaSerialize
        + jolt_field::Unreduced
        + jolt_field::MulBaseUnreduced<F>,
    B: crate::backend::OpaqueStage3Kernel<F, E> + crate::backend::ProverHandleFamily<F, E>,
{
    if setup_contribution_mode == SetupContributionMode::Direct {
        return Ok(None);
    }
    let next_level_params = next_level_params
        .ok_or_else(|| AkitaError::InvalidSetup("offloaded Stage 3 requires a successor".into()))?;
    let level =
        u32::try_from(level).map_err(|_| AkitaError::Internal("fold level exceeds u32".into()))?;
    let _stage3_span = tracing::info_span!(
        "stage3_sumcheck",
        level,
        stage2_rounds = sumcheck_challenges.len(),
        d_a = lp.d_a(),
    )
    .entered();
    let (claim, mut stage3, rounds) = prepare_stage3_session(
        backend,
        session,
        level,
        expanded,
        prefix_slots,
        lp,
        next_level_params,
        instance,
        tau1,
        alpha,
        sumcheck_challenges,
        relation_address_geometry,
        grinding,
        inherited,
    )?;
    let mut kernel = Stage3Sumcheck {
        backend,
        session: &mut stage3,
        claim,
        rounds,
        next_round: 0,
        field: std::marker::PhantomData,
    };
    // Stage 3's rounds are public in both modes: the setup product depends
    // only on the public setup and public challenges.
    let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new_public(
        grinding,
        akita_params::SumcheckProtocol::Stage3,
        level,
        0,
    );
    let (setup_prefix_point, _) = akita_sumcheck::prove_sumcheck::<F, E, _, _>(
        &mut kernel,
        &mut channel,
        akita_sumcheck::SumcheckShape::new(rounds, akita_params::SETUP_SUMCHECK_DEGREE)?,
        0,
    )?;
    let setup_prefix_eval = backend.finish_stage3(stage3)?;
    akita_types::stage3_prefix_eval::<F, E, _>(grinding, level, setup_prefix_eval)?;
    Ok(Some(Stage3ProveOutput {
        setup_prefix_eval,
        setup_prefix_point,
    }))
}

pub(super) struct Stage3Sumcheck<
    'a,
    F: Field,
    E: Field,
    B: crate::backend::OpaqueStage3Kernel<F, E>,
> {
    pub(super) backend: &'a B,
    pub(super) session: &'a mut B::Stage3SessionHandle,
    pub(super) claim: E,
    pub(super) rounds: usize,
    pub(super) next_round: usize,
    pub(super) field: std::marker::PhantomData<F>,
}

impl<F: Field, E: Field, B: crate::backend::OpaqueStage3Kernel<F, E>>
    akita_sumcheck::SumcheckKernel<E> for Stage3Sumcheck<'_, F, E, B>
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn degree_bound(&self) -> usize {
        akita_params::SETUP_SUMCHECK_DEGREE
    }
    fn input_claim(&self) -> E {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        self.backend
            .stage3_round_polynomial(self.session, round, claim)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        self.backend
            .bind_stage3_challenge(self.session, round, challenge)?;
        self.next_round += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.next_round != self.rounds {
            return Err(AkitaError::Internal(
                "stage 3 sumcheck finished before all rounds were bound".into(),
            ));
        }
        Ok(())
    }
}

struct Stage2Sumcheck<
    'a,
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueStage2Kernel<F, E>,
> {
    backend: &'a B,
    session: &'a mut B::Stage2SessionHandle,
    claim: E,
    rounds: usize,
    field: std::marker::PhantomData<F>,
}
impl<F: Field + CanonicalEncoding, E: Field, B: crate::backend::OpaqueStage2Kernel<F, E>>
    akita_sumcheck::SumcheckKernel<E> for Stage2Sumcheck<'_, F, E, B>
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn degree_bound(&self) -> usize {
        3
    }
    fn input_claim(&self) -> E {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        self.backend
            .stage2_round_polynomial(self.session, round, claim)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        self.backend
            .bind_stage2_challenge(self.session, round, challenge)
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        Ok(())
    }
}
