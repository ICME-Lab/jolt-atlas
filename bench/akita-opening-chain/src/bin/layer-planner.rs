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
use akita_schedules::{ResolvedScheduleRow, ValidatedScheduleCatalog};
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
        "weights" | "weights-exp" | "weights-exp-rounding" => {
            vec![21, 20, 20, 21, mlp_vars, mlp_vars, mlp_vars]
        }
        "one-weight-exp" => vec![21],
        "aligned-attention-exp" | "aligned-attention-exp-rounding" => {
            vec![21, 21, 21, 21, mlp_vars, mlp_vars, mlp_vars]
        }
        "aligned-all-exp" => vec![mlp_vars; 7],
        _ => return Err("unknown case".into()),
    };
    let mut dense_profiles = vec![(state_vars, base.profiles().final_group)];
    for (name, vars) in
        std::iter::once(("input", state_vars)).chain(weights.into_iter().map(|v| ("weight", v)))
    {
        let p = if let Some((_, profile)) = dense_profiles.iter().find(|(dim, _)| *dim == vars) {
            *profile
        } else {
            let profile = dense_row(&recursive, vars)?.profiles().final_group;
            dense_profiles.push((vars, profile));
            profile
        };
        println!(
            "group {name} vars={vars} outer_basis={}",
            p.outer.digits.log_basis
        );
        groups.push(PrecommittedProducer::try_new(p, dense_contract)?);
    }
    let exponent_vars = std::env::args()
        .nth(7)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(28);
    let mut lookups = Vec::new();
    if case.contains("exp") {
        lookups.push(("exp", exponent_vars));
    }
    if case.ends_with("-rounding") {
        lookups.push(("rounding", 29));
    }
    for (name, vars) in lookups {
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(vars));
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
            "group {name} vars={vars} reps=3 outer_basis={}",
            p.outer.digits.log_basis
        );
        let one = PrecommittedProducer::try_new(p, onehot_contract)?;
        groups.extend([one; 3]);
    }
    let layers: usize = std::env::args()
        .nth(4)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(2);
    let first_basis: u32 = std::env::args()
        .nth(5)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(3);
    let later_basis: u32 = std::env::args()
        .nth(6)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(first_basis);
    let mut rows: Vec<ResolvedScheduleRow> = Vec::new();
    let mut cycle: Option<(usize, usize)> = None;
    println!("layers={layers} first_basis_floor={first_basis} later_basis_floor={later_basis}");
    for layer in 1..=layers {
        let mut producers = if let Some(previous) = rows.last() {
            groups[0] =
                PrecommittedProducer::try_new(previous.profiles().final_group, dense_contract)?;
            successor(previous.schedule())?
        } else {
            Vec::new()
        };
        let carry_groups = producers.len();
        producers.extend_from_slice(&groups);
        println!(
            "planning layer={layer} groups={} carry_groups={carry_groups}",
            producers.len() + 1
        );
        let row = match cycle {
            Some((start, period)) => rows[start + (layer - 1 - start) % period].clone(),
            None => plan_grouped(
                &base,
                producers,
                if layer == 1 { first_basis } else { later_basis },
            )?,
        };
        if let Some(previous) = rows.last() {
            validate_carried_root(previous.schedule(), row.schedule())?;
            if row.profiles().precommitteds[carry_groups] != previous.profiles().final_group {
                return Err("boundary state profile mismatch".into());
            }
        }
        let schedule = row.schedule();
        let digits = schedule.root.output_witness_len;
        let bits = schedule.root.params.witness_log_basis();
        println!(
            "layer={layer} carry_coeffs={digits} bits_per_digit={bits} ideal_packed_bytes={} suffix_folds={} setup_prefix={}",
            (digits * bits as usize).div_ceil(8),
            schedule.recursive_folds.len(),
            schedule.recursive_folds.first().is_some_and(|fold| fold.params.setup_prefix().is_some()),
        );
        if cycle.is_none() {
            if let Some(start) = rows
                .iter()
                .skip(1)
                .position(|old| old.schedule() == schedule && old.profiles() == row.profiles())
                .map(|i| i + 1)
            {
                let period = layer - 1 - start;
                println!(
                    "repeat layer={layer} earlier_layer={} period={period}",
                    start + 1
                );
                cycle = Some((start, period));
            }
        }
        rows.push(row);
    }
    let mut unique = Vec::new();
    for row in &rows {
        if !unique
            .iter()
            .any(|old: &&ResolvedScheduleRow| old.selection() == row.selection())
        {
            unique.push(row);
        }
    }
    if !unique.is_empty() {
        let mut max_vars = 0;
        let mut max_polynomials = 0;
        for row in &unique {
            let layout = row.profiles().opening_layout()?;
            max_vars = max_vars.max(layout.max_num_vars());
            max_polynomials = max_polynomials.max(layout.num_total_polynomials());
        }
        let catalog = ValidatedScheduleCatalog::try_new(
            Cfg::schedule_family_name(),
            unique
                .iter()
                .map(|row| (row.profiles().clone(), row.schedule().clone())),
            &policy_of::<Cfg>(CHUNKS),
            Cfg::ring_challenge_config,
        )?;
        TrustedScheduleCatalog::<Cfg>::new(catalog, CHUNKS)?;
        println!("catalog validated unique_rows={} max_vars={max_vars} max_polynomials={max_polynomials}", unique.len());
    }
    Ok(())
}
