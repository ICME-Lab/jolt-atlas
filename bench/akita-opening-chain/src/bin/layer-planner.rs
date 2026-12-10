use akita_config::{
    policy_of, proof_optimized::fp64, test_support::workspace_schedule_catalog, CommitmentConfig,
    RecursiveCommitmentConfig, TrustedScheduleCatalog,
};
use akita_params::sis::{CommittedSourceClass, CommittedSourceContract};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams, FoldSchedule,
    GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
};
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

fn dense_row(
    catalog: &TrustedScheduleCatalog<Cfg>,
    vars: usize,
) -> Result<ResolvedScheduleRow, Error> {
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(vars));
    if let Ok(row) = catalog.resolve_key(&key) {
        return Ok(row.clone());
    }
    println!("no trusted dense singleton row for vars={vars}; trying planner");
    let policy = policy_of::<Cfg>(CHUNKS);
    let schedule = akita_planner::find_schedule(
        &key,
        Cfg::committed_source_contract()?,
        &[],
        &policy,
        Cfg::ring_challenge_config,
    )?
    .schedule;
    let p = GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)?;
    Ok(ResolvedScheduleRow::try_new(
        CommittedGroupBatchProfile {
            final_group: p,
            precommitteds: vec![],
        },
        schedule,
        &policy,
    )?)
}

fn main() -> Result<(), Error> {
    let case = std::env::args().nth(1).ok_or("supply case")?;
    let recursive = workspace_schedule_catalog::<Cfg>(CHUNKS)?;
    let state_vars = std::env::args()
        .nth(2)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(20);
    let mlp_vars = std::env::args()
        .nth(3)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(22);
    let base = dense_row(&recursive, state_vars)?;
    let dense_contract = Cfg::committed_source_contract()?;
    let onehot_contract = fp64::OneHot::committed_source_contract()?;
    let mut groups = Vec::new();
    let weights: Vec<usize> = match case.as_str() {
        "states" | "exp" => vec![],
        "weights" | "weights-exp" => vec![21, 20, 20, 21, mlp_vars, mlp_vars, mlp_vars],
        "one-weight-exp" => vec![21],
        _ => return Err("unknown case".into()),
    };
    for (name, vars) in
        std::iter::once(("input", state_vars)).chain(weights.into_iter().map(|v| ("weight", v)))
    {
        let row = if vars == state_vars {
            base.clone()
        } else {
            dense_row(&recursive, vars)?
        };
        let p = row.profiles().final_group;
        println!(
            "group {name} vars={vars} outer_basis={}",
            p.outer.digits.log_basis
        );
        groups.push(PrecommittedProducer::try_new(p, dense_contract)?);
    }
    if case.contains("exp") {
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(28));
        let mut policy = policy_of::<fp64::OneHot>(CHUNKS);
        policy.opening_basis_range.1 = 3;
        let s = akita_planner::find_schedule(
            &key,
            onehot_contract,
            &[],
            &policy,
            fp64::OneHot::ring_challenge_config,
        )?
        .schedule;
        let p = GroupCommitPhaseParams::try_from_params(key.final_group, &s.root.params)?;
        println!(
            "group exp vars=28 reps=3 outer_basis={}",
            p.outer.digits.log_basis
        );
        let one = PrecommittedProducer::try_new(p, onehot_contract)?;
        groups.extend([one; 3]);
    }
    println!("planning A groups={}", groups.len() + 1);
    let a = plan_grouped(&base, groups.clone(), 3)?;
    println!("A live={}", a.schedule().root.output_witness_len);
    let boundary_profile = a.profiles().final_group;
    println!(
        "A output matches initial input profile: {}",
        boundary_profile == base.profiles().final_group
    );
    groups[0] = PrecommittedProducer::try_new(boundary_profile, dense_contract)?;
    let extra = successor(a.schedule())?;
    println!("planning B groups={}", groups.len() + extra.len() + 1);
    let b = plan_grouped(&base, extra.into_iter().chain(groups).collect(), 3)?;
    validate_carried_root(a.schedule(), b.schedule())?;
    println!("B live={}", b.schedule().root.output_witness_len);
    Ok(())
}
