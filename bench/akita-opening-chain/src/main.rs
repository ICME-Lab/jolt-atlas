use akita_config::{
    policy_of, proof_optimized::fp64, test_support::workspace_schedule_catalog, CommitmentConfig,
    RecursiveCommitmentConfig, TrustedScheduleCatalog,
};
use akita_cpu_backend::{CommitOutput, CpuBackend, DensePoly, GroupContext, OneHotPoly};
use akita_params::sis::{CommittedSourceClass, CommittedSourceContract};
use akita_params::{
    lagrange_weights, ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams,
    FoldSchedule, GroupCommitPhaseParams, OpeningScheduleSelection, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
use akita_prover::execution::{OpeningChainProver, OpeningFoldStage};
use akita_prover::SetupPrefixProverRegistry;
use akita_schedules::{ResolvedScheduleRow, ValidatedScheduleCatalog};
use akita_types::opening_claims::validate_carried_root;
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::{AkitaVerifier, SetupPolicy};
use jolt_field::{Ring, Zero};
use std::time::Instant;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::{filter, Layer};

type Cfg = RecursiveCommitmentConfig<fp64::Dense>;
type F = fp64::Field;
type E = fp64::ExtensionField;
type Error = Box<dyn std::error::Error>;
type Backend = CpuBackend<F, E>;
type Handle = akita_cpu_backend::CommitmentHandle<F, E>;
type Stage<'a> = OpeningFoldStage<'a, E, Handle, F>;

const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

fn main() {
    let layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_timer(tracing_subscriber::fmt::time::uptime())
        .with_target(false)
        .with_span_events(FmtSpan::CLOSE)
        .with_filter(filter::filter_fn(|meta| {
            meta.is_span() && meta.name().starts_with("opening_")
        }));
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(layer)).unwrap();
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            if let Err(error) = run() {
                eprintln!("{error:?}");
                std::process::exit(1);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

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
) -> Result<ResolvedScheduleRow, Error> {
    let request = GroupedGenerationRequest::new(main.profiles().final_group.group, precommitted);
    let key = request.key();
    let default = policy_of::<Cfg>(CHUNKS);
    let mut policy = default.clone();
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

fn point(nv: usize, salt: u64) -> Vec<E> {
    (0..nv)
        .map(|i| E::new(F::from_u64(i as u64 + salt + 2), F::from_u64(i as u64 + 1)))
        .collect()
}

struct Input {
    dense: CommitOutput<F, E>,
    lookup: Option<(CommitOutput<F, E>, Vec<E>, E)>,
    dense_point: Vec<E>,
    dense_value: E,
    dense_salt: u64,
}

fn dense_source(nv: usize, salt: u64) -> Vec<F> {
    (0..1_u64 << nv)
        .map(|i| F::from_u64((i * (31 + 2 * salt) + 7 + salt) % 997))
        .collect()
}

fn input(
    backend: &Backend,
    catalog: &TrustedScheduleCatalog<Cfg>,
    lookup_catalog: &TrustedScheduleCatalog<fp64::OneHot>,
    row: &ResolvedScheduleRow,
    lookup: Option<GroupCommitPhaseParams>,
    salt: u64,
) -> Result<Input, Error> {
    let profile = &row.profiles().final_group;
    let nv = profile.group.num_vars();
    let coefficients = dense_source(nv, salt);
    let dense_point = point(nv, salt);
    let mut eval: Vec<_> = coefficients.iter().map(|&x| E::new(x, F::zero())).collect();
    for &r in &dense_point {
        for i in 0..eval.len() / 2 {
            eval[i] = eval[2 * i] + (eval[2 * i + 1] - eval[2 * i]) * r;
        }
        eval.truncate(eval.len() / 2);
    }
    let dense_value = eval[0];
    let dense = backend.commit(
        catalog,
        &backend.import_source(vec![DensePoly::from_field_evals(nv, &coefficients)?])?,
        GroupContext::explicit(profile),
    )?;
    let lookup = if let Some(profile) = lookup {
        let vars = profile.group.num_vars();
        let point = point(vars, salt + 10);
        let choices: Vec<_> = (0..1_usize << (vars - 4))
            .map(|i| ((i + 43) % 97 != 0).then_some(((i ^ (i >> 5)) as u64 * 13 + salt) as u8 & 15))
            .collect();
        let hot = lagrange_weights(&point[..4])?;
        let weights = lagrange_weights(&point[4..])?;
        let value = choices
            .iter()
            .zip(weights)
            .fold(E::zero(), |sum, (index, weight)| {
                sum + index.map_or(E::zero(), |index| hot[usize::from(index)] * weight)
            });
        let source = backend.import_source(vec![OneHotPoly::<F, u8>::new(16, choices)?])?;
        Some((
            backend.commit(lookup_catalog, &source, GroupContext::explicit(&profile))?,
            point,
            value,
        ))
    } else {
        None
    };
    Ok(Input {
        dense,
        lookup,
        dense_point,
        dense_value,
        dense_salt: salt,
    })
}

impl Input {
    fn stage(&self, selection: OpeningScheduleSelection) -> Result<Stage<'_>, Error> {
        self.stage_with_dense(selection, &self.dense)
    }

    fn stage_with_dense<'a>(
        &'a self,
        selection: OpeningScheduleSelection,
        dense: &'a CommitOutput<F, E>,
    ) -> Result<Stage<'a>, Error> {
        let mut claims = Vec::new();
        let mut handles = Vec::new();
        if let Some((lookup, point, value)) = &self.lookup {
            claims.push(PolynomialGroupClaims::new(
                point.clone(),
                vec![*value],
                &lookup.committed_group,
            )?);
            handles.push(lookup.private_handle.clone());
        }
        claims.push(PolynomialGroupClaims::new(
            self.dense_point.clone(),
            vec![self.dense_value],
            &dense.committed_group,
        )?);
        handles.push(dense.private_handle.clone());
        Ok(Stage {
            statement: GroupBatchStatement::new(selection, OpeningClaims::from_groups(claims)?)?,
            handles,
        })
    }
}

fn carry_log(
    stage: &str,
    schedule: &FoldSchedule,
    size: &akita_prover::execution::OpeningCarrySize,
    bytes: usize,
) -> Result<(), Error> {
    let producers = successor(schedule)?;
    let profiles = producers.iter().map(|p| p.descriptor()).collect::<Vec<_>>();
    let witness = profiles.last().ok_or("missing carry profile")?;
    println!(
        "carry {stage} logical={} packed_bytes={} commitment_coefficients={} setup_prefix={} root_wire_bytes={} point_vars={} A_dim={} A_rank={} A_basis={} A_digits={} B_dim={} B_rank={} B_basis={} B_digits={} slots_per_block={} live_blocks={} B_slices={:?} payload={:?} relation={:?}",
        size.logical_coefficients, size.packed_witness_bytes.ok_or("CPU witness is not packed")?,
        size.commitment_coefficients, size.setup_prefix, bytes, witness.group.num_vars(),
        witness.inner.matrix.ring_dimension(), witness.inner.matrix.output_rank(), witness.inner.digits.log_basis, witness.inner.digits.num_digits,
        witness.outer.matrix.ring_dimension(), witness.outer.matrix.output_rank(), witness.outer.digits.log_basis, witness.outer.digits.num_digits,
        witness.blocks.positions_per_block, witness.blocks.live_blocks, witness.outer_slice_count,
        schedule.recursive_folds[0].params.payload_mode, schedule.recursive_folds[0].params.ring_relation_mode,
    );
    for profile in profiles {
        println!("carry_profile {stage} {profile:?}");
    }
    Ok(())
}

fn run() -> Result<(), Error> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let nv = args.first().map_or(Ok(21), |arg| arg.parse())?;
    let lookup_vars = args.get(1).map(|arg| arg.parse()).transpose()?;
    let plan_only = args.iter().any(|arg| arg == "--plan-only");
    let catalog = workspace_schedule_catalog::<Cfg>(CHUNKS)?;
    for row in catalog.rows() {
        println!(
            "catalog_row vars={} prefix_levels={:?}",
            row.profiles().final_group.group.num_vars(),
            row.schedule()
                .recursive_folds
                .iter()
                .enumerate()
                .filter(|(_, step)| step.params.setup_prefix().is_some())
                .map(|(i, _)| i + 1)
                .collect::<Vec<_>>()
        );
    }
    let base = catalog.resolve_key(&ScheduleLookupKey::single(
        PolynomialGroupLayout::singleton(nv),
    ))?;
    let lookup_catalog = workspace_schedule_catalog::<fp64::OneHot>(CHUNKS)?;
    let lookup = if let Some(vars) = lookup_vars {
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(vars));
        let contract = fp64::OneHot::committed_source_contract()?;
        let profile = if args.iter().any(|arg| arg == "--lookup-dense-profile") {
            workspace_schedule_catalog::<fp64::Dense>(CHUNKS)?
                .resolve_key(&key)?
                .profiles()
                .final_group
        } else {
            let mut lookup_policy = policy_of::<fp64::OneHot>(CHUNKS);
            if let Some(cap) = args
                .iter()
                .find_map(|arg| arg.strip_prefix("--lookup-basis-cap="))
            {
                lookup_policy.opening_basis_range.1 = cap.parse()?;
            }
            let schedule = akita_planner::find_schedule(
                &key,
                contract,
                &[],
                &lookup_policy,
                fp64::OneHot::ring_challenge_config,
            )?
            .schedule;
            GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)?
        };
        println!("lookup_profile {:?}", profile);
        Some(PrecommittedProducer::try_new(profile, contract)?)
    } else {
        None
    };
    println!("planning A");
    let a_row = if let Some(lookup) = lookup {
        plan_grouped(base, vec![lookup])?
    } else {
        base.clone()
    };
    println!("planning B");
    let b_row = plan_grouped(
        base,
        successor(a_row.schedule())?
            .into_iter()
            .chain(lookup)
            .collect(),
    )?;
    println!("planning C");
    let c_row = plan_grouped(
        base,
        successor(b_row.schedule())?
            .into_iter()
            .chain(lookup)
            .collect(),
    )?;
    validate_carried_root(a_row.schedule(), b_row.schedule())?;
    validate_carried_root(b_row.schedule(), c_row.schedule())?;
    for (label, row) in [("A", &a_row), ("B", &b_row), ("C", &c_row)] {
        println!("planned {label} logical={} basis={} root_prefix={} selection={:?} new_group_matches_baseline={}",
            row.schedule().root.output_witness_len, row.schedule().root.params.witness_log_basis(),
            row.schedule().recursive_folds.first().is_some_and(|fold| fold.params.setup_prefix().is_some()),
            row.selection().row_digest, row.profiles().final_group == a_row.profiles().final_group);
    }
    if plan_only {
        return Ok(());
    }

    let mut rows = vec![&a_row, &b_row, &c_row];
    rows.dedup_by_key(|row| row.selection());
    let validated = ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        rows.iter()
            .map(|row| (row.profiles().clone(), row.schedule().clone())),
        &policy_of::<Cfg>(CHUNKS),
        Cfg::ring_challenge_config,
    )?;
    let scheme = AkitaCommitmentScheme::new(TrustedScheduleCatalog::<Cfg>::new(validated, CHUNKS)?);
    let catalog = scheme.schedules();
    let layouts = rows
        .iter()
        .map(|row| row.profiles().opening_layout())
        .collect::<Result<Vec<_>, _>>()?;
    let max_vars = layouts
        .iter()
        .map(|layout| layout.max_num_vars())
        .max()
        .unwrap();
    let max_polys = layouts
        .iter()
        .map(|layout| layout.num_total_polynomials())
        .max()
        .unwrap();
    let setup = scheme.setup_prover(max_vars, max_polys)?;
    let backend = Backend::new(setup.expanded.clone())?;
    let mut ids = Vec::new();
    for (row, layout) in rows.iter().zip(&layouts) {
        ids.extend(akita_config::required_setup_prefix_slot_ids_for_schedule(
            row.schedule(),
            layout,
        )?);
    }
    ids.sort();
    ids.dedup();
    let prefixes = backend.import_setup_prefixes(&setup.prefix_slots, &ids)?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let descriptor = setup.expanded.descriptor();
    let profile = lookup.map(PrecommittedProducer::descriptor);

    let a = input(&backend, catalog, &lookup_catalog, &a_row, profile, 1)?;
    let domain = b"akita-opening-chain/three";
    let mut wire = akita_transcript::new_prover_channel(domain);
    let mut chain =
        OpeningChainProver::<Cfg, _>::new(descriptor, catalog, &prefixes, &backend, &mut wire);
    println!("phase abc A");
    let carry = chain.fold(a.stage(a_row.selection())?, b_row.selection())?;
    let a_bytes = chain.transcript_mut().narg_string().len();
    carry_log("A->B", a_row.schedule(), &carry, a_bytes)?;

    let b = input(&backend, catalog, &lookup_catalog, &b_row, profile, 2)?;
    println!("phase abc B");
    let carry = chain.fold(b.stage(b_row.selection())?, c_row.selection())?;
    let ab_bytes = chain.transcript_mut().narg_string().len();
    carry_log("B->C", b_row.schedule(), &carry, ab_bytes - a_bytes)?;

    let c = input(&backend, catalog, &lookup_catalog, &c_row, profile, 3)?;
    println!("phase abc C + suffix");
    chain.close(c.stage(c_row.selection())?, None)?;
    let proof = wire.narg_string();
    let mut verify = verifier.opening_chain(proof, domain, SetupPolicy::Check(None));
    verify.fold(a.stage(a_row.selection())?.statement, b_row.selection())?;
    verify.fold(b.stage(b_row.selection())?.statement, c_row.selection())?;
    verify.close(c.stage(c_row.selection())?.statement)?;
    println!(
        "three_verified proof_bytes={} root_C_plus_suffix_bytes={}",
        proof.len(),
        proof.len() - ab_bytes
    );

    // B has the same polynomial, point and evaluation in both measurements.
    // Use the same commitment if it is admitted by the standalone schedule.
    let standalone_b = if b_row.profiles().final_group == a_row.profiles().final_group {
        None
    } else {
        let source = backend.import_source(vec![DensePoly::from_field_evals(
            nv,
            &dense_source(nv, b.dense_salt),
        )?])?;
        Some(backend.commit(
            catalog,
            &source,
            GroupContext::explicit(&a_row.profiles().final_group),
        )?)
    };
    println!("baseline_exact_commitments={}", standalone_b.is_none());
    for sample in 0..3 {
        measure(
            "AB",
            sample,
            descriptor,
            catalog,
            &prefixes,
            &backend,
            &verifier,
            Some(a.stage(a_row.selection())?),
            b.stage(b_row.selection())?,
        )?;
        measure(
            "A",
            sample,
            descriptor,
            catalog,
            &prefixes,
            &backend,
            &verifier,
            None,
            a.stage(a_row.selection())?,
        )?;
        measure(
            "B",
            sample,
            descriptor,
            catalog,
            &prefixes,
            &backend,
            &verifier,
            None,
            b.stage_with_dense(a_row.selection(), standalone_b.as_ref().unwrap_or(&b.dense))?,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn measure(
    name: &str,
    sample: usize,
    setup: &akita_types::AkitaSetupDescriptor,
    catalog: &TrustedScheduleCatalog<Cfg>,
    prefixes: &SetupPrefixProverRegistry<F, Handle>,
    backend: &Backend,
    verifier: &AkitaVerifier<Cfg>,
    first: Option<Stage<'_>>,
    last: Stage<'_>,
) -> Result<(), Error> {
    println!("phase {name} sample={sample}");
    let domain = format!("akita-chain-benchmark/{name}/{sample}");
    let mut channel = akita_transcript::new_prover_channel(domain.as_bytes());
    let mut chain =
        OpeningChainProver::<Cfg, _>::new(setup, catalog, prefixes, backend, &mut channel);
    let started = Instant::now();
    let first_statement = first.as_ref().map(|stage| stage.statement.clone());
    let earlier = if let Some(first) = first {
        chain.fold(first, last.statement.selection())?;
        Some(chain.transcript_mut().narg_string().len())
    } else {
        None
    };
    let closing = Instant::now();
    chain.close(
        Stage {
            statement: last.statement.clone(),
            handles: last.handles.clone(),
        },
        None,
    )?;
    let proved = started.elapsed().as_secs_f64();
    let final_prove = closing.elapsed().as_secs_f64();
    let proof = channel.narg_string();
    let mut verify = verifier.opening_chain(proof, domain.as_bytes(), SetupPolicy::Check(None));
    let verify_started = Instant::now();
    if let Some(first) = first_statement {
        verify.fold(first, last.statement.selection())?;
    }
    let verify_closing = Instant::now();
    verify.close(last.statement)?;
    println!("measurement {name} sample={sample} proof_bytes={} prove_s={proved:.6} verify_s={:.6} final_prove_s={final_prove:.6} final_verify_s={:.6} first_fold_bytes={}", proof.len(), verify_started.elapsed().as_secs_f64(), verify_closing.elapsed().as_secs_f64(), earlier.unwrap_or(0));
    Ok(())
}
