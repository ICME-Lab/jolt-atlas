use akita_config::{policy_of, proof_optimized::fp64, test_support::workspace_schedule_catalog, CommitmentConfig, RecursiveCommitmentConfig};
use akita_params::sis::{CommittedSourceClass, CommittedSourceContract};
use akita_params::{ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams, FoldSchedule, GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey};
use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
use akita_schedules::ResolvedScheduleRow;
use akita_types::opening_claims::validate_carried_root;
type Cfg = RecursiveCommitmentConfig<fp64::Dense>;
type Error = Box<dyn std::error::Error>;
const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
fn successor(schedule: &FoldSchedule) -> Result<Vec<PrecommittedProducer>, Error> {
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
    let mut decomposition = Cfg::decomposition();
    decomposition.log_commit_bound = schedule.root.params.witness_log_basis();
    decomposition.log_open_bound = Some(64);
    producers.push(PrecommittedProducer::try_new(
        profile,
        CommittedSourceContract::try_new(CommittedSourceClass::BalancedSignedDigit, decomposition)?,
    )?);
    Ok(producers)
}

fn plan_grouped(
    main: &ResolvedScheduleRow,
    precommitted: Vec<PrecommittedProducer>,
    floor: u32,
) -> Result<ResolvedScheduleRow, Error> {
    let request = GroupedGenerationRequest::new(main.profiles().final_group.group, precommitted);
    let key = request.key();
    let default = policy_of::<Cfg>(CHUNKS);
    let mut policy = default.clone();
    policy.opening_basis_range.0 = policy.opening_basis_range.0.max(floor);
    for profile in &key.precommitteds {
        policy.opening_basis_range.0 = policy
            .opening_basis_range
            .0
            .max(profile.outer.digits.log_basis);
    }
    let contract = Cfg::committed_source_contract()?;
    let schedule = akita_planner::find_adapted_schedule(
        main,
        &request,
        contract,
        &policy,
        Cfg::ring_challenge_config,
    )
    .or_else(|error| {
        eprintln!("guided schedule: {error}; trying full search");
        akita_planner::find_schedule(
            &key,
            contract,
            &request.source_contracts(),
            &policy,
            Cfg::ring_challenge_config,
        )
    })?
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


fn main() -> Result<(), Error> {

    let recursive = workspace_schedule_catalog::<Cfg>(CHUNKS)?;
    let standard_contract = fp64::OneHot::committed_source_contract()?;
    for (nv, lookup_nv, floor) in [(23, 16, 3), (21, 20, 3), (23, 20, 4), (23, 20, 5), (23, 29, 3)] {
        println!("trial dense={nv} lookup={lookup_nv} A_floor={floor}");
        let result = (|| -> Result<(), Error> {
            let base = recursive.resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::singleton(nv)))?;
            let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(lookup_nv));
            let mut lookup_policy = policy_of::<fp64::OneHot>(CHUNKS);
            lookup_policy.opening_basis_range.1 = 3;
            let schedule = akita_planner::find_schedule(&key, standard_contract, &[], &lookup_policy, fp64::OneHot::ring_challenge_config)?.schedule;
            let lookup_profile = GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)?;
            println!("lookup basis={} A={} B={}", lookup_profile.outer.digits.log_basis, lookup_profile.inner.matrix.ring_dimension(), lookup_profile.outer.matrix.ring_dimension());
            let lookup = PrecommittedProducer::try_new(lookup_profile, standard_contract)?;
            let a = plan_grouped(base, vec![lookup], floor)?;
            println!("A live={} prefix={}", a.schedule().root.output_witness_len, a.schedule().recursive_folds[0].params.setup_prefix().is_some());
            let b = plan_grouped(base, successor(a.schedule())?.into_iter().chain([lookup]).collect(), 3)?;
            println!("B live={} prefix={}", b.schedule().root.output_witness_len, b.schedule().recursive_folds[0].params.setup_prefix().is_some());
            let c = plan_grouped(base, successor(b.schedule())?.into_iter().chain([lookup]).collect(), 3)?;
            validate_carried_root(a.schedule(), b.schedule())?;
            validate_carried_root(b.schedule(), c.schedule())?;
            println!("PASS dense={nv} lookup={lookup_nv}");
            Ok(())
        })();
        match result {
            Ok(()) => {},
            Err(e) => eprintln!("failed {nv}/{lookup_nv}: {e}"),
        }
    }
    Ok(())
}
