use std::{
    fs::{self, File},
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

use akita_config::{
    policy_of, test_support::workspace_schedule_catalog, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_fold_check::segment::{
    akita::{self, Config, Prover},
    scalar,
    schedule::{plan_grouped, selector_profile},
    selector::BITS,
    Result,
};
use akita_params::ChunkedWitnessCfg;
use akita_planner::emit::PrecommittedProducer;
use akita_schedules::ValidatedScheduleCatalog;

#[path = "qwen3-layer/artifact.rs"]
mod artifact;

fn words(reader: &mut impl Read, len: usize) -> Result<Vec<i64>> {
    let mut bytes = vec![0; len.checked_mul(8).ok_or("model input size overflow")?];
    reader.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("expected QWEN3_INPUT [--size | --plan]")?;
    let mut plan_only = false;
    let mut size_only = false;
    let mut save = None;
    let mut verify = None;
    let mut max_trace_vars = None;
    while let Some(arg) = args.next() {
        if arg == "--size" && !size_only && !plan_only {
            size_only = true;
        } else if arg == "--plan" && !plan_only && !size_only {
            plan_only = true;
        } else if arg == "--trace-shard-vars" && max_trace_vars.is_none() {
            max_trace_vars = Some(
                args.next()
                    .ok_or("missing trace shard width")?
                    .to_str()
                    .ok_or("invalid trace shard width")?
                    .parse::<usize>()?,
            );
        } else if arg == "--save" && save.is_none() {
            save = Some((
                PathBuf::from(args.next().ok_or("missing public statement output")?),
                PathBuf::from(args.next().ok_or("missing proof output")?),
            ));
        } else if arg == "--verify" && verify.is_none() {
            verify = Some(PathBuf::from(args.next().ok_or("missing proof input")?));
        } else {
            return Err("expected INPUT [--size | --plan] [--trace-shard-vars N] [--save STATEMENT PROOF] or STATEMENT --verify PROOF".into());
        }
    }
    if let Some(proof) = verify {
        if plan_only || size_only || max_trace_vars.is_some() || save.is_some() {
            return Err("--verify takes a trusted statement and proof only".into());
        }
        let bytes = fs::read(path)?;
        let statement = bytes
            .strip_prefix(b"QW10PUBL")
            .ok_or("invalid public statement format")?;
        artifact::verify(statement, &proof)?;
        println!("Qwen3 layer verified from public statement and proof");
        return Ok(());
    }
    if let Some((statement, proof)) = &save {
        if plan_only
            || size_only
            || statement == proof
            || statement == Path::new(&path)
            || proof == Path::new(&path)
        {
            return Err("use distinct output paths and omit --plan with --save".into());
        }
    }
    let mut reader = BufReader::new(File::open(path)?);
    let mut header = [0; 8];
    reader.read_exact(&mut header)?;
    if &header != b"QWEN3S10" {
        return Err("invalid Qwen3 input format".into());
    }
    let layout = artifact::layout(&mut reader)?;
    let roles = [0, 1, 2, 3];
    let (sizes, selector_rows) = layout.registered_layout(roles)?;
    println!("Input, weights, trace and output field elements: {sizes:?}");
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let builtin = workspace_schedule_catalog::<Config>(chunks)?;
    let choose = |size: usize| {
        builtin
            .rows()
            .filter(|row| {
                let layout = row.profiles().final_group.group;
                row.profiles().precommitteds.is_empty()
                    && layout.num_polynomials() == 1
                    && layout.num_vars() >= size.next_power_of_two().ilog2() as usize
            })
            .min_by_key(|row| row.profiles().final_group.group.num_vars())
            .ok_or("no shipped dense profile covers the Qwen3 group")
    };
    let trace_limit = builtin
        .rows()
        .filter(|row| {
            row.profiles().precommitteds.is_empty()
                && row.profiles().final_group.group.num_polynomials() == 1
                && max_trace_vars
                    .is_none_or(|limit| row.profiles().final_group.group.num_vars() <= limit)
        })
        .map(|row| row.profiles().final_group.group.num_vars())
        .max()
        .ok_or("no shipped profile for the trace shard cap")?;
    let max_shard = 1_usize
        .checked_shl(trace_limit as u32)
        .ok_or("trace shard overflow")?;
    let trace_profile = choose(sizes[2].min(max_shard))?
        .profiles()
        .final_group
        .clone();
    let trace_shard_len = 1 << trace_profile.group.num_vars();
    let trace_shards = sizes[2].div_ceil(trace_shard_len);
    let partitions = vec![1, 1, trace_shards, 1];
    let mut profiles = vec![
        choose(sizes[0])?.profiles().final_group.clone(),
        choose(sizes[1])?.profiles().final_group.clone(),
    ];
    profiles.extend(std::iter::repeat_n(trace_profile, trace_shards));
    println!(
        "Trace shards: {trace_shards}, {} elements per shard",
        trace_shard_len
    );
    let vars = (selector_rows.next_power_of_two().ilog2() as usize + BITS).clamp(20, 29);
    let selector_shards = selector_rows.div_ceil(1 << (vars - BITS));
    println!("Native Shout selectors: {selector_rows} rows in {selector_shards} shards of {vars} variables");
    if size_only {
        return Ok(());
    }
    let selector = selector_profile(vars)?;
    let selector_profiles = vec![selector.descriptor(); selector_shards];
    let contract = Config::committed_source_contract()?;
    let row = plan_grouped(
        choose(sizes[3])?,
        profiles
            .iter()
            .cloned()
            .map(|profile| PrecommittedProducer::try_new(profile, contract))
            .chain(std::iter::repeat_n(Ok(selector), selector_shards))
            .collect::<std::result::Result<Vec<_>, _>>()?,
    )?;
    println!("Grouped Akita schedule selected");
    if plan_only {
        return Ok(());
    }

    let input = words(&mut reader, sizes[0])?;
    let weights = words(&mut reader, sizes[1])?;
    if reader.read(&mut [0])? != 0 {
        return Err("unexpected trailing Qwen3 data".into());
    }
    let catalog = TrustedScheduleCatalog::new(
        ValidatedScheduleCatalog::try_new(
            Config::schedule_family_name(),
            [(row.profiles().clone(), row.schedule().clone())],
            &policy_of::<Config>(chunks),
            Config::ring_challenge_config,
        )?,
        chunks,
    )?;
    let saved_catalog = if save.is_some() {
        Some(catalog.to_artifact_bytes()?)
    } else {
        None
    };
    let opening_layout = row.profiles().opening_layout()?;
    let prover = Prover::setup(
        catalog,
        opening_layout.max_num_vars(),
        opening_layout.num_total_polynomials(),
    )?;
    let verifier = prover.verifier()?;
    let (registered, weight) = layout.register_weights(&prover, &profiles[1], &weights)?;
    let mut witness = layout.execute_registered(roles, &registered, &input, &weights)?;
    let mut logical = std::mem::take(&mut witness.dense).into_iter();
    let program = layout.compile_registered(roles, &registered)?;
    let input = logical.next().ok_or("missing input witness")?;
    let weights = logical.next().ok_or("missing weights witness")?;
    let trace = logical.next().ok_or("missing trace witness")?;
    let output = logical.next().ok_or("missing output witness")?;
    witness.dense.push(input);
    witness.dense.push(weights);
    let mut trace = trace.into_iter();
    for _ in 0..trace_shards {
        witness
            .dense
            .push(trace.by_ref().take(trace_shard_len).collect());
    }
    witness.dense.push(output);
    profiles.push(row.profiles().final_group.clone());
    for (source, profile) in witness.dense.iter_mut().zip(&profiles) {
        source.resize(1 << profile.group.num_vars(), scalar(0));
    }
    let mut committed = vec![prover.commit(&profiles[0], &witness.dense[0])?, weight];
    for (group, source) in profiles[2..].iter().zip(&witness.dense[2..]) {
        committed.push(prover.commit(group, source)?);
    }
    let selectors = program.commit_selectors(&prover, &witness, &partitions, &selector_profiles)?;
    let statement = program.bind_sharded(
        committed
            .iter()
            .map(|group| group.committed_group.clone())
            .collect(),
        partitions,
        selectors
            .iter()
            .map(|group| group.committed_group.clone())
            .collect(),
    )?;
    committed.extend(selectors);
    let proof = prover.prove(&statement, row.selection(), &witness, &committed)?;
    drop(witness);
    drop(prover);
    akita::verify(&verifier, &statement, row.selection(), &proof)?;
    if let Some(((statement_path, proof_path), catalog)) = save.zip(saved_catalog) {
        artifact::save(
            &statement_path,
            &proof_path,
            &layout,
            &statement,
            &catalog,
            &proof,
        )?;
    }
    println!(
        "Qwen3 layer verified: reductions={} opening={}",
        proof.reductions.len(),
        proof.opening.len()
    );
    Ok(())
}
