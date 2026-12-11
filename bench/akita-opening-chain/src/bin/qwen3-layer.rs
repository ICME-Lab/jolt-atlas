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

#[path = "qwen3-layer/chain.rs"]
mod chain;

#[path = "qwen3-layer/cuda_public.rs"]
mod cuda_public;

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
    if path == "--cuda-chain-inventory" {
        let checkpoint = args.next().ok_or("missing checkpoint")?;
        let count = args.next().ok_or("missing layer count")?
            .into_string().map_err(|_| "invalid layer count")?.parse()?;
        if args.next().is_some() {
            return Err("unexpected argument".into());
        }
        return chain::cuda_inventory(BufReader::new(File::open(checkpoint)?), count);
    }
    if path == "--cuda-chain-export" || path == "--cuda-chain-verify" {
        let catalog = PathBuf::from(args.next().ok_or("missing catalog")?);
        let checkpoint = PathBuf::from(args.next().ok_or("missing checkpoint")?);
        let case = PathBuf::from(args.next().ok_or("missing CUDA case directory")?);
        let count = args
            .next()
            .ok_or("missing layer count")?
            .into_string()
            .map_err(|_| "invalid layer count")?
            .parse()?;
        if args.next().is_some() {
            return Err("unexpected argument".into());
        }
        return cuda_public::chain_case(
            &catalog,
            &checkpoint,
            &case,
            count,
            path == "--cuda-chain-verify",
        );
    }
    if path == "--cuda-public" || path == "--cuda-statement" {
        let catalog = fs::read(args.next().ok_or("expected a schedule catalog")?)?;
        let row: usize = args
            .next()
            .ok_or("expected catalog row")?
            .into_string()
            .map_err(|_| "invalid catalog row")?
            .parse()?;
        let input = args.next().ok_or("expected checkpoint input path")?;
        let layout = chain::read_layout(&mut BufReader::new(File::open(input)?))?;
        let output = PathBuf::from(args.next().ok_or("expected output path")?);
        if path == "--cuda-statement" {
            let payloads = fs::read(args.next().ok_or("expected GPU commitment payloads")?)?;
            let registered_weights = args.next().map(fs::read).transpose()?;
            if args.next().is_some() {
                return Err("unexpected argument".into());
            }
            return cuda_public::statement(
                &layout,
                &catalog,
                row,
                &payloads,
                registered_weights.as_deref(),
                &output,
            );
        }
        if args.next().is_some() {
            return Err("unexpected argument".into());
        }
        return cuda_public::export(&layout, &catalog, row, &output);
    }
    if path == "--cuda-selector-layout" {
        let output = args
            .next()
            .ok_or("expected --cuda-selector-layout OUTPUT")?;
        if args.next().is_some() {
            return Err("expected --cuda-selector-layout OUTPUT".into());
        }
        return chain::cuda_selector_layout(std::io::stdin().lock(), File::create(output)?);
    }
    if path == "--cuda-trace-oracle" {
        let output = args.next().ok_or("expected --cuda-trace-oracle OUTPUT")?;
        if args.next().is_some() {
            return Err("expected --cuda-trace-oracle OUTPUT".into());
        }
        return chain::cuda_trace_oracle(std::io::stdin().lock(), File::create(output)?);
    }
    if path == "--chain" || path == "--trace-chain" {
        let layers = args.next().ok_or("missing chain layer count")?;
        let layers = layers
            .to_str()
            .ok_or("invalid chain layer count")?
            .parse()?;
        if path == "--trace-chain" {
            if args.next().is_some() {
                return Err("expected --trace-chain LAYERS".into());
            }
            return chain::trace(std::io::stdin().lock(), layers);
        }
        let catalog = args.next().map(fs::read).transpose()?;
        if args.next().is_some() {
            return Err(
                "expected --chain LAYERS [CATALOG] with the checkpoint stream on stdin".into(),
            );
        }
        return chain::run(std::io::stdin().lock(), layers, catalog.as_deref());
    }
    let mut plan_only = false;
    let mut size_only = false;
    let mut save = None;
    let mut verify = None;
    while let Some(arg) = args.next() {
        if arg == "--size" && !size_only && !plan_only {
            size_only = true;
        } else if arg == "--plan" && !plan_only && !size_only {
            plan_only = true;
        } else if arg == "--save" && save.is_none() {
            save = Some((
                PathBuf::from(args.next().ok_or("missing public statement output")?),
                PathBuf::from(args.next().ok_or("missing proof output")?),
            ));
        } else if arg == "--verify" && verify.is_none() {
            verify = Some(PathBuf::from(args.next().ok_or("missing proof input")?));
        } else {
            return Err("expected INPUT [--size | --plan] [--save STATEMENT PROOF] or STATEMENT --verify PROOF".into());
        }
    }
    if let Some(proof) = verify {
        if plan_only || size_only || save.is_some() {
            return Err("--verify takes a trusted statement and proof only".into());
        }
        let bytes = fs::read(path)?;
        artifact::verify(&bytes, &proof)?;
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
    let layout = chain::read_layout(&mut reader)?;
    let roles = [0, 1, 2];
    let (sizes, selector_rows) = layout.registered_layout(roles)?;
    println!("Input, weights and output field elements: {sizes:?}");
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
    let partitions = vec![1; 3];
    let mut profiles = vec![
        choose(sizes[0])?.profiles().final_group.clone(),
        choose(sizes[1])?.profiles().final_group.clone(),
    ];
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
        choose(sizes[2])?,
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
    let program = layout.compile_registered(roles, &registered)?;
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
