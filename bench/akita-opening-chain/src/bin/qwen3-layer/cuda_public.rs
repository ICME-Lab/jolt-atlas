//! Public setup and statement artifacts for one CUDA layer.
use std::{
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::Path,
};

use akita_config::{
    policy_of, proof_optimized::fp64, transcript_instance_descriptor, CommitmentConfig,
    TrustedScheduleCatalog,
};
use akita_fold_check::segment::{akita::Config, qwen::Layout, Result, Segment};
use akita_params::{BasisMode, ChunkedWitnessCfg, GrindingSite, GroupCommitPhaseParams};
use akita_pcs::AkitaCommitmentScheme;
use akita_schedules::ValidatedScheduleCatalog;
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{Commitment, CommittedGroup, RingVec};
use jolt_field::{Ring, Zero};
use jolt_transcript::{BytesMsg, Shake128};
use spongefish::Encoding;

type F = fp64::Field;
type Profiles = Vec<GroupCommitPhaseParams>;

fn word(out: &mut impl Write, n: usize) -> Result<()> {
    out.write_all(&u64::try_from(n)?.to_le_bytes())?;
    Ok(())
}

fn row(bytes: &[u8], index: usize) -> Result<(TrustedScheduleCatalog<Config>, Profiles)> {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let catalog = TrustedScheduleCatalog::<Config>::from_artifact_bytes(bytes, chunks)?;
    let row = catalog
        .rows()
        .nth(index)
        .ok_or("unknown CUDA schedule row")?;
    let profiles = row
        .profiles()
        .precommitteds
        .iter()
        .chain([&row.profiles().final_group])
        .copied()
        .collect();
    let selected = ValidatedScheduleCatalog::try_new(
        Config::schedule_family_name(),
        [(row.profiles().clone(), row.schedule().clone())],
        &policy_of::<Config>(chunks),
        Config::ring_challenge_config,
    )?;
    Ok((TrustedScheduleCatalog::new(selected, chunks)?, profiles))
}

fn commitment(
    profile: GroupCommitPhaseParams,
    payload: Option<&mut &[u8]>,
) -> Result<CommittedGroup<F>> {
    let map = profile.outer_compression_plan()?;
    let degree = map
        .maps()
        .last()
        .ok_or("missing final commitment map")?
        .ring_dimension();
    let mut fields = vec![F::zero(); map.terminal_coefficients()];
    if let Some(payload) = payload {
        for field in &mut fields {
            let mut bytes = [0; 8];
            payload.read_exact(&mut bytes)?;
            let n = u64::from_le_bytes(bytes);
            if n >= u64::MAX - 58 {
                return Err("noncanonical commitment coefficient".into());
            }
            *field = F::from_u64(n);
        }
    }
    Ok(CommittedGroup::new(
        profile,
        Commitment::new(RingVec::from_coeffs_with_ring_dim(fields, degree)?),
    )?)
}

fn bind(layout: &Layout, mut groups: Vec<CommittedGroup<F>>) -> Result<Segment> {
    if groups.len() < 4 {
        return Err("expected input, weights, selectors and output commitments".into());
    }
    let output = groups.pop().unwrap();
    let selectors = groups.split_off(2);
    groups.push(output);
    let model = layout.trusted_registration(groups[1].clone())?;
    layout
        .compile_registered([0, 1, 2], &model)?
        .bind_sharded(groups, vec![1; 3], selectors)
}

pub(super) fn export(layout: &Layout, catalog: &[u8], index: usize, dir: &Path) -> Result<()> {
    let (catalog, profiles) = row(catalog, index)?;
    let groups = profiles
        .into_iter()
        .map(|p| commitment(p, None))
        .collect::<Result<Vec<_>>>()?;
    let segment = bind(layout, groups.clone())?;
    let scheme = AkitaCommitmentScheme::new(catalog.clone());
    let row = catalog.rows().next().ok_or("missing CUDA schedule")?;
    let shape = row.profiles().opening_layout()?;
    let setup = scheme.setup_prover(shape.max_num_vars(), shape.num_total_polynomials())?;
    let (grinding, descriptor) = transcript_instance_descriptor::<F, Config>(
        setup.expanded.descriptor(),
        &shape,
        row.selection(),
        row.schedule(),
        BasisMode::Lagrange,
        None,
    )?;
    if grinding
        .runs()
        .iter()
        .any(|x| matches!(x.site(), GrindingSite::SumcheckRound { .. }) && x.grind_bits() != 0)
    {
        return Err("CUDA opening requires the sumcheck-round-no-Pow policy".into());
    }

    fs::create_dir_all(dir)?;
    let mut binding = BufWriter::new(File::create(dir.join("binding"))?);
    let offsets = segment.write_cuda_binding(&mut binding)?;
    binding.flush()?;
    segment.write_cuda_arithmetic(BufWriter::new(File::create(dir.join("arithmetic"))?))?;
    segment.write_cuda_projections(BufWriter::new(File::create(dir.join("projections"))?))?;
    segment.write_cuda_nonlinear(BufWriter::new(File::create(dir.join("nonlinear"))?))?;
    let model_preamble = Segment::cuda_reduction_preamble();
    fs::write(dir.join("model-preamble"), model_preamble)?;
    let id = spongefish::derive_session_id::<Shake128>(&akita_transcript::STANDALONE_SESSION_TAG);
    fs::write(dir.join("opening-session-id"), id.as_bytes())?;
    let preamble = [
        akita_transcript::PROTOCOL_TAG.as_slice(),
        BytesMsg(descriptor.as_slice()).encode().as_ref(),
    ]
    .concat();
    fs::write(dir.join("opening-preamble"), preamble)?;
    fs::write(dir.join("catalog.akita"), catalog.to_artifact_bytes()?)?;
    layout.write_cuda_selector_layout(BufWriter::new(File::create(dir.join("selectors"))?))?;

    let mut out = BufWriter::new(File::create(dir.join("commitments"))?);
    out.write_all(b"QW17COM1")?;
    word(&mut out, groups.len())?;
    for (i, group) in groups.iter().enumerate() {
        // Statement order places the output before the selectors. Akita
        // opens that same output last as the schedule's final group.
        let statement_index = if i + 1 == groups.len() {
            2
        } else if i >= 2 {
            i + 1
        } else {
            i
        };
        word(&mut out, offsets[statement_index])?;
        let count = group
            .profile()
            .outer_compression_plan()?
            .terminal_coefficients();
        word(&mut out, count)?;
        let mut prefix = akita_transcript::COMMITMENT_DIGEST_TAG.to_vec();
        group.serialize_with_mode(&mut prefix, Compress::No)?;
        prefix.truncate(prefix.len() - count * 8);
        word(&mut out, prefix.len())?;
        out.write_all(&prefix)?;
    }
    out.flush()?;
    let mut matrix = BufWriter::new(File::create(dir.join("matrix"))?);
    for x in setup.expanded.shared_matrix().as_field_slice() {
        matrix.write_all(&x.to_canonical_u64().to_le_bytes())?;
    }
    matrix.flush()?;
    Ok(())
}

pub(super) fn statement(
    layout: &Layout,
    catalog: &[u8],
    index: usize,
    mut payload: &[u8],
    registered_weights: Option<&[u8]>,
    output: &Path,
) -> Result<()> {
    let (catalog, profiles) = row(catalog, index)?;
    if let Some(registered) = registered_weights {
        let [input, weight, ..] = profiles.as_slice() else {
            return Err("missing registered model group".into());
        };
        let offset = input.outer_compression_plan()?.terminal_coefficients() * 8;
        let size = weight.outer_compression_plan()?.terminal_coefficients() * 8;
        if payload.get(offset..offset + size) != Some(registered) {
            return Err("weight commitment differs from the registered model".into());
        }
    }
    let groups = profiles
        .into_iter()
        .map(|p| commitment(p, Some(&mut payload)))
        .collect::<Result<Vec<_>>>()?;
    if !payload.is_empty() {
        return Err("extra bytes in GPU commitment payloads".into());
    }
    let segment = bind(layout, groups)?;
    let mut out = BufWriter::new(File::create(output)?);
    super::artifact::write_statement(&mut out, layout, &segment, &catalog.to_artifact_bytes()?)?;
    out.flush()?;
    Ok(())
}
