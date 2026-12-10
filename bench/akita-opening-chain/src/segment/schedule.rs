//! Schedule construction shared by the accumulator experiment and segment prover.
use akita_config::{policy_of, CommitmentConfig};
use akita_params::{
    sis::{CommittedSourceClass, CommittedSourceContract},
    ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams, FoldSchedule,
    GroupCommitPhaseParams, PolynomialGroupLayout,
};
use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
use akita_schedules::ResolvedScheduleRow;

use super::akita::Config;

const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

pub fn selector_profile(vars: usize) -> Result<PrecommittedProducer, Box<dyn std::error::Error>> {
    use akita_config::proof_optimized::fp64::OneHot;

    let key = akita_params::ScheduleLookupKey::single(PolynomialGroupLayout::singleton(vars));
    let contract = OneHot::committed_source_contract()?;
    let mut policy = policy_of::<OneHot>(CHUNKS);
    policy.opening_basis_range.1 = 3;
    let schedule =
        akita_planner::find_schedule(&key, contract, &[], &policy, OneHot::ring_challenge_config)?
            .schedule;
    let profile = GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)?;
    Ok(PrecommittedProducer::try_new(profile, contract)?)
}

pub fn successor(
    schedule: &FoldSchedule,
) -> Result<Vec<PrecommittedProducer>, Box<dyn std::error::Error>> {
    let params = &schedule
        .recursive_folds
        .first()
        .ok_or("no outer successor")?
        .params;
    let mut producers = Vec::new();
    if let Some(id) = params.setup_prefix().and_then(|group| group.slot_id()) {
        let profile = id.commitment_profile;
        let decomposition = DecompositionParams {
            log_basis: profile.inner.digits.log_basis,
            log_commit_bound: profile.inner.matrix.sis_modulus_profile().field_bits(),
            log_open_bound: None,
        };
        producers.push(PrecommittedProducer::try_new(
            profile,
            CommittedSourceContract::try_new(
                CommittedSourceClass::BalancedSignedDigit,
                decomposition,
            )?,
        )?);
    }
    let len = schedule.root.output_witness_len;
    let layout =
        PolynomialGroupLayout::singleton(len.next_power_of_two().trailing_zeros() as usize);
    let profile = GroupCommitPhaseParams::try_from_params(layout, params)?;
    let mut decomposition = Config::decomposition();
    decomposition.log_commit_bound = schedule.root.params.witness_log_basis();
    decomposition.log_open_bound = Some(64);
    producers.push(PrecommittedProducer::try_new(
        profile,
        CommittedSourceContract::try_new(CommittedSourceClass::BalancedSignedDigit, decomposition)?,
    )?);
    Ok(producers)
}

pub fn plan_grouped(
    main: &ResolvedScheduleRow,
    precommitted: Vec<PrecommittedProducer>,
) -> Result<ResolvedScheduleRow, Box<dyn std::error::Error>> {
    let request = GroupedGenerationRequest::new(main.profiles().final_group.group, precommitted);
    let key = request.key();
    let default = policy_of::<Config>(CHUNKS);
    let mut policy = default.clone();
    for profile in &key.precommitteds {
        policy.opening_basis_range.0 = policy
            .opening_basis_range
            .0
            .max(profile.outer.digits.log_basis);
    }
    let contract = Config::committed_source_contract()?;
    let schedule = akita_planner::find_adapted_schedule(
        main,
        &request,
        contract,
        &policy,
        Config::ring_challenge_config,
    )?
    .schedule;
    let profile = GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)?;
    Ok(ResolvedScheduleRow::try_new(
        CommittedGroupBatchProfile {
            final_group: profile,
            precommitteds: key.precommitteds,
        },
        schedule,
        &default,
    )?)
}
