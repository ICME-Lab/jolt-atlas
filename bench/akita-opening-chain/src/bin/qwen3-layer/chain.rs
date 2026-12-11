use std::{
    io::{BufWriter, Read, Write},
    time::Instant,
};

use akita_config::TrustedScheduleCatalog;
use akita_fold_check::segment::{
    akita::{self, Config, GroupWitness, Prover, Stage},
    scalar,
    schedule::successor,
    selector::LANES,
    Result,
};
use akita_params::ChunkedWitnessCfg;
use akita_types::opening_claims::validate_carried_root;

use super::{artifact, words};

const CATALOG: &[u8] = include_bytes!("../../../results/qwen3-v16-schedule-1024.akita");
const SESSION: &[u8] = b"qwen3-0.6b/q10/cpu-chain/v2";
const ROLES: [usize; 3] = [0, 1, 2];

pub(super) fn read_layout(
    reader: &mut impl Read,
) -> Result<akita_fold_check::segment::qwen::Layout> {
    let mut magic = [0; 8];
    reader.read_exact(&mut magic)?;
    match &magic {
        b"QWEN3S11" => artifact::layout(reader, false, false, false, false),
        b"QWEN3S12" => artifact::layout(reader, true, false, false, false),
        b"QWEN3S13" => artifact::layout(reader, true, true, false, false),
        b"QWEN3S14" => artifact::layout(reader, true, true, true, false),
        b"QWEN3S15" => artifact::layout(reader, true, true, false, true),
        _ => Err("invalid Qwen3 checkpoint stream".into()),
    }
}

fn hidden_values(values: &[akita_config::proof_optimized::fp64::Field]) -> Vec<i64> {
    const MODULUS: u64 = u64::MAX - 58;
    values
        .iter()
        .map(|value| {
            let value = value.to_canonical_u64();
            if value > MODULUS / 2 {
                -((MODULUS - value) as i64)
            } else {
                value as i64
            }
        })
        .collect()
}

pub fn cuda_selector_layout(mut reader: impl Read, output: impl Write) -> Result<()> {
    read_layout(&mut reader)?.write_cuda_selector_layout(output)
}

pub fn cuda_inventory(mut reader: impl Read, count: usize) -> Result<()> {
    if !(1..=5).contains(&count) {
        return Err("expected one to five checkpoint layers".into());
    }
    let mut input_range = None;
    for layer in 0..count {
        let mut layout = read_layout(&mut reader)?;
        let sizes = layout.registered_sizes(ROLES)?;
        if layer == 0 {
            let mut input = (&mut reader).take(u64::try_from(sizes[0].checked_mul(8).ok_or("input size overflow")?)?);
            std::io::copy(&mut input, &mut std::io::sink())?;
            if input.limit() != 0 {
                return Err("truncated Qwen3 input".into());
            }
        }
        let weights = words(&mut reader, sizes[1])?;
        if std::env::var_os("QWEN_VIRTUAL_PROJECTIONS").is_some() {
            layout.certify_virtual_projections(&weights)?;
        }
        let selectors = layout.cuda_selector_rows(input_range)?;
        println!("layer={layer} tokens={} dense={sizes:?} selector_rows={selectors}", layout.tokens);
        input_range = Some(layout.activation_bits);
    }
    if reader.read(&mut [0])? != 0 {
        return Err("extra data after the final Qwen3 layer".into());
    }
    Ok(())
}

pub fn cuda_trace_oracle(mut reader: impl Read, output: impl Write) -> Result<()> {
    let layout = read_layout(&mut reader)?;
    let (sizes, selector_rows) = layout.registered_layout(ROLES)?;
    let input = words(&mut reader, sizes[0])?;
    let weights = words(&mut reader, sizes[1])?;
    let witness = layout.trace_registered(ROLES, &input, &weights)?;
    let (exponent, gap_bits, silu_check) = layout.cuda_trace_layout()?;
    let (banks, keys) = witness.qwen_selector_bytes(
        layout.exponent_selector_chunks(),
        layout.silu.len().next_power_of_two().ilog2().div_ceil(4) as usize,
    );
    if keys.len() != selector_rows {
        return Err("CUDA trace fixture does not match the registered selector count".into());
    }
    let mut out = BufWriter::new(output);
    out.write_all(if !layout.attention_windows.is_empty() {
        b"QWCUTR05"
    } else if layout.mlp_q8 {
        b"QWCUTR04"
    } else if layout.reuse_exponent_quotient {
        b"QWCUTR03"
    } else if layout.compact_nonlinear {
        b"QWCUTR02"
    } else {
        b"QWCUTR01"
    })?;
    for value in [
        layout.tokens,
        layout.hidden,
        layout.heads,
        layout.kv_heads,
        layout.head_width,
        layout.intermediate,
        layout.activation_bits as usize,
        layout.weight_bits as usize,
        layout.qk_gain_bits[0] as usize,
        layout.qk_gain_bits[1] as usize,
        layout.exponent_shift as usize,
        gap_bits as usize,
        exponent.len(),
        *exponent.iter().max().ok_or("empty exponent table")? as usize,
        layout.epsilon as usize,
        silu_check as usize,
        selector_rows,
    ]
    .into_iter()
    .chain(banks)
    .chain(layout.compact_nonlinear.then_some(layout.gated_bits as usize))
    .chain(layout.attention_windows.iter().copied())
    {
        out.write_all(&u64::try_from(value)?.to_le_bytes())?;
    }
    let hidden = hidden_values(&witness.dense[2][..sizes[2]]);
    for values in [
        &input,
        &weights,
        &layout.cos,
        &layout.sin,
        &exponent,
        &layout.silu,
        &hidden,
    ] {
        for &value in values {
            out.write_all(&i32::try_from(value)?.to_le_bytes())?;
        }
    }
    out.write_all(&keys)?;
    out.flush()?;
    Ok(())
}

pub fn trace(mut reader: impl Read, count: usize) -> Result<()> {
    if !(1..=28).contains(&count) {
        return Err("expected between 1 and 28 checkpoint layers".into());
    }
    let mut previous = None;
    let start = Instant::now();
    for index in 0..count {
        let layout = read_layout(&mut reader)?;
        let (sizes, selector_rows) = layout.registered_layout(ROLES)?;
        let input = match previous.take() {
            Some(input) => input,
            None => words(&mut reader, sizes[0])?,
        };
        let weights = words(&mut reader, sizes[1])?;
        let witness = layout.trace_registered(ROLES, &input, &weights)?;
        let [gated, down, hidden] = witness.mlp_ranges.ok_or("missing Qwen3 MLP trace ranges")?;
        previous = Some(hidden_values(&witness.dense[2][..sizes[2]]));
        eprintln!(
            "layer={} selector_rows={selector_rows} gated={gated:?} down={down:?} hidden={hidden:?}",
            index + 1
        );
    }
    if reader.read(&mut [0])? != 0 {
        return Err("unexpected trailing checkpoint data".into());
    }
    eprintln!(
        "trace_complete layers={count} elapsed_s={:.3}",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn run(mut reader: impl Read, count: usize, schedules: Option<&[u8]>) -> Result<()> {
    if !(1..=28).contains(&count) {
        return Err("expected between 1 and 28 checkpoint layers".into());
    }
    let total = Instant::now();
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let catalog = TrustedScheduleCatalog::<Config>::from_artifact_bytes(
        schedules.unwrap_or(CATALOG),
        chunks,
    )?;
    let first = catalog
        .rows()
        .min_by_key(|row| row.profiles().precommitteds.len())
        .ok_or("missing first Qwen3 schedule")?;
    let sources = &first.profiles().precommitteds;
    let selector_profiles = sources
        .get(2..)
        .filter(|profiles| !profiles.is_empty())
        .ok_or("missing first Qwen3 schedule sources")?;
    let selector_capacity = selector_profiles
        .iter()
        .try_fold(0_usize, |capacity, profile| {
            let rows = 1_usize
                .checked_shl(profile.group.num_vars() as u32)
                .ok_or("selector domain overflow")?
                / LANES;
            capacity
                .checked_add(rows)
                .ok_or("selector capacity overflow")
        })?;
    let mut rows = vec![first];
    while rows.len() < count {
        let previous = *rows.last().unwrap();
        let mut expected: Vec<_> = successor(previous.schedule())?
            .iter()
            .map(|producer| producer.descriptor())
            .collect();
        expected.push(previous.profiles().final_group);
        expected.extend_from_slice(&sources[1..]);
        let mut matches = catalog
            .rows()
            .filter(|row| row.profiles().precommitteds == expected);
        let next = matches.next().ok_or("missing Qwen3 successor schedule")?;
        if matches.next().is_some() {
            return Err("ambiguous Qwen3 successor schedule".into());
        }
        validate_carried_root(previous.schedule(), next.schedule())?;
        rows.push(next);
    }
    let layouts = rows
        .iter()
        .map(|row| row.profiles().opening_layout())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let selections: Vec<_> = rows.iter().map(|row| row.selection()).collect();
    let vars = layouts
        .iter()
        .map(|layout| layout.max_num_vars())
        .max()
        .unwrap();
    let groups = layouts
        .iter()
        .map(|layout| layout.num_total_polynomials())
        .max()
        .unwrap();
    eprintln!("setup start layers={count} max_vars={vars} max_groups={groups}");
    let prover = Prover::setup(catalog.clone(), vars, groups)?;
    let verifier = prover.verifier()?;
    eprintln!("setup done elapsed_s={:.3}", total.elapsed().as_secs_f64());

    let mut previous: Option<(Vec<i64>, GroupWitness)> = None;
    let mut previous_start = total;
    let mut public_layouts = Vec::new();
    let (commitments, proof) = prover.prove_forward_map(
        SESSION,
        &selections,
        |index| {
            if index > 0 {
                eprintln!(
                    "layer={} folded elapsed_s={:.3}",
                    index,
                    previous_start.elapsed().as_secs_f64()
                );
            }
            let start = Instant::now();
            previous_start = start;
            let layout = read_layout(&mut reader)?;
            if schedules.is_none() && layout.tokens != 1024 {
                return Err("the built-in schedule catalog was selected for 1,024 tokens".into());
            }
            let (sizes, selector_rows) = layout.registered_layout(ROLES)?;
            if selector_rows > selector_capacity {
                return Err(format!(
                    "layer {} has {selector_rows} selector rows, outside the scheduled shard count",
                    index + 1
                )
                .into());
            }
            let (input, input_handle) = match previous.take() {
                Some((input, handle)) => (input, Some(handle)),
                None => (words(&mut reader, sizes[0])?, None),
            };
            let weights = words(&mut reader, sizes[1])?;
            let (registered, weight) = layout.register_weights(&prover, &sources[1], &weights)?;
            eprintln!(
                "layer={} weights_ready elapsed_s={:.3} selector_rows={selector_rows}",
                index + 1,
                start.elapsed().as_secs_f64()
            );
            let mut witness = layout.execute_registered(ROLES, &registered, &input, &weights)?;
            drop(weights);
            drop(input);
            eprintln!(
                "layer={} trace_ready elapsed_s={:.3}",
                index + 1,
                start.elapsed().as_secs_f64()
            );
            let program = layout.compile_registered(ROLES, &registered)?;
            let input_profile = if index == 0 {
                &sources[0]
            } else {
                &rows[index - 1].profiles().final_group
            };
            let output_profile = &rows[index].profiles().final_group;
            for (data, profile) in
                witness
                    .dense
                    .iter_mut()
                    .zip([input_profile, &sources[1], output_profile])
            {
                let len = 1 << profile.group.num_vars();
                if data.len() > len {
                    return Err("Qwen3 tensor exceeds its scheduled domain".into());
                }
                data.resize(len, scalar(0));
            }
            let input_handle = match input_handle {
                Some(handle) => handle,
                None => prover.commit(input_profile, &witness.dense[0])?,
            };
            let output = prover.commit(output_profile, &witness.dense[2])?;
            if index + 1 < count {
                let next = hidden_values(&witness.dense[2][..sizes[2]]);
                previous = Some((
                    next,
                    GroupWitness {
                        committed_group: output.committed_group.clone(),
                        private_handle: output.private_handle.clone(),
                    },
                ));
            }
            let partitions = vec![1; ROLES.len()];
            let selectors =
                program.commit_selectors(&prover, &witness, &partitions, selector_profiles)?;
            let mut handles = vec![input_handle, weight, output];
            let segment = program.bind_sharded(
                handles
                    .iter()
                    .map(|handle| handle.committed_group.clone())
                    .collect(),
                partitions,
                selectors
                    .iter()
                    .map(|handle| handle.committed_group.clone())
                    .collect(),
            )?;
            handles.extend(selectors);
            public_layouts.push(layout);
            eprintln!(
                "layer={} commitments_ready elapsed_s={:.3}",
                index + 1,
                start.elapsed().as_secs_f64()
            );
            Ok(Stage {
                segment,
                witness,
                handles,
            })
        },
        |segment| (segment.groups, segment.partitions, segment.selectors),
    )?;
    eprintln!(
        "layer={count} closed elapsed_s={:.3}",
        previous_start.elapsed().as_secs_f64()
    );
    if reader.read(&mut [0])? != 0 {
        return Err("unexpected trailing checkpoint data".into());
    }
    drop(prover);
    let start = Instant::now();
    let mut statements = public_layouts.into_iter().zip(commitments);
    akita::verify_forward_with(&verifier, SESSION, &selections, &proof, |index| {
        let (layout, (groups, partitions, selectors)) =
            statements.next().ok_or("missing public Qwen3 statement")?;
        let registered = layout.trusted_registration(groups[1].clone())?;
        eprintln!(
            "layer={} verify_start elapsed_s={:.3}",
            index + 1,
            start.elapsed().as_secs_f64()
        );
        layout
            .compile_registered(ROLES, &registered)?
            .bind_sharded(groups, partitions, selectors)
    })?;
    eprintln!(
        "verified layers={count} proof_bytes={} opening_bytes={} verify_s={:.3} total_s={:.3}",
        proof.opening.len() + proof.reductions.iter().map(Vec::len).sum::<usize>(),
        proof.opening.len(),
        start.elapsed().as_secs_f64(),
        total.elapsed().as_secs_f64()
    );
    Ok(())
}
