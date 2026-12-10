use std::{
    fs::File,
    io::{BufReader, Read},
};

use akita_config::{
    policy_of, test_support::workspace_schedule_catalog, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_fold_check::segment::{
    akita::{self, Config, Prover},
    qwen::Layout,
    scalar,
    schedule::plan_grouped,
    Result,
};
use akita_params::ChunkedWitnessCfg;
use akita_planner::emit::PrecommittedProducer;
use akita_schedules::ValidatedScheduleCatalog;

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
    let path = args.next().ok_or("expected QWEN3_INPUT [--plan]")?;
    let plan_only = match args.next() {
        None => false,
        Some(arg) if arg == "--plan" && args.next().is_none() => true,
        _ => return Err("expected QWEN3_INPUT [--plan]".into()),
    };
    let mut reader = BufReader::new(File::open(path)?);
    let mut header = [0; 8];
    reader.read_exact(&mut header)?;
    if &header != b"QWEN3Q10" {
        return Err("invalid Qwen3 input format".into());
    }
    let dims = words(&mut reader, 10)?;
    let dim = |i: usize| usize::try_from(dims[i]);
    let rotary = dim(0)?
        .checked_mul(dim(4)? / 2)
        .ok_or("rotary data size overflow")?;
    let layout = Layout {
        tokens: dim(0)?,
        hidden: dim(1)?,
        heads: dim(2)?,
        kv_heads: dim(3)?,
        head_width: dim(4)?,
        intermediate: dim(5)?,
        activation_bits: dims[6].try_into()?,
        weight_bits: dims[7].try_into()?,
        epsilon: dims[8],
        exponent_scale: dims[9],
        cos: words(&mut reader, rotary)?,
        sin: words(&mut reader, rotary)?,
        exp: words(&mut reader, 4096)?,
        silu: words(&mut reader, 32769)?,
    };
    let roles = [0, 1, 2, 3];
    let sizes = layout.registered_sizes(roles)?;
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
    let profiles = sizes
        .iter()
        .take(3)
        .map(|&size| choose(size).map(|row| row.profiles().final_group.clone()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let contract = Config::committed_source_contract()?;
    let row = plan_grouped(
        choose(sizes[3])?,
        profiles
            .iter()
            .cloned()
            .map(|profile| PrecommittedProducer::try_new(profile, contract))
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
    let profiles = [
        &profiles[0],
        &profiles[1],
        &profiles[2],
        &row.profiles().final_group,
    ];
    for (source, profile) in witness.iter_mut().zip(profiles) {
        source.resize(1 << profile.group.num_vars(), scalar(0));
    }
    let committed = [
        prover.commit(profiles[0], &witness[0])?,
        weight,
        prover.commit(profiles[2], &witness[2])?,
        prover.commit(profiles[3], &witness[3])?,
    ];
    let statement = program.bind(
        committed
            .iter()
            .map(|group| group.committed_group.clone())
            .collect(),
    )?;
    let proof = prover.prove(&statement, row.selection(), &witness, &committed)?;
    drop(witness);
    drop(prover);
    akita::verify(&verifier, &statement, row.selection(), &proof)?;
    println!(
        "Qwen3 layer verified: reductions={} opening={}",
        proof.reductions.len(),
        proof.opening.len()
    );
    Ok(())
}
