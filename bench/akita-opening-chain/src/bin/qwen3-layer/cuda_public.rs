//! Public setup and statement artifacts for one CUDA layer.
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, Write},
    path::Path,
};

use akita_config::{
    policy_of, proof_optimized::fp64, transcript_instance_descriptor, CommitmentConfig,
    TrustedScheduleCatalog,
};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_fold_check::segment::{
    akita::{self, Config},
    qwen::Layout,
    scalar,
    schedule::successor,
    selector::BITS,
    Result, Segment,
};
use akita_params::{BasisMode, ChunkedWitnessCfg, GrindingSite, GroupCommitPhaseParams};
use akita_pcs::AkitaCommitmentScheme;
use akita_schedules::ValidatedScheduleCatalog;
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{
    opening_claims::{validate_carried_root, CARRIED_ROOT_TAG},
    Commitment, CommittedGroup, RingVec,
};
use akita_verifier::SetupPolicy;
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

fn bind(
    layout: &Layout,
    mut groups: Vec<CommittedGroup<F>>,
    input_range: Option<u32>,
) -> Result<Segment> {
    if groups.len() < 4 {
        return Err("expected input, weights, selectors and output commitments".into());
    }
    let output = groups.pop().unwrap();
    let selectors = groups.split_off(2);
    groups.push(output);
    let model = layout.trusted_registration(groups[1].clone())?;
    let program = layout.compile_cuda(&model, input_range)?;
    let mut remaining = program.selector_rows();
    for selector in &selectors {
        if remaining == 0 {
            return Err("CUDA schedule has an empty trailing Shout group".into());
        }
        let vars = selector
            .profile()
            .group
            .num_vars()
            .checked_sub(BITS)
            .ok_or("CUDA Shout group is smaller than its 16-way domain")?;
        let capacity = 1usize
            .checked_shl(u32::try_from(vars)?)
            .ok_or("CUDA Shout group capacity overflow")?;
        remaining = remaining.saturating_sub(capacity);
    }
    if remaining != 0 {
        return Err("CUDA schedule is too small for the Shout rows".into());
    }
    program.bind_sharded(groups, vec![1; 3], selectors)
}

pub(super) fn export(layout: &Layout, catalog: &[u8], index: usize, dir: &Path) -> Result<()> {
    let (catalog, profiles) = row(catalog, index)?;
    let groups = profiles
        .into_iter()
        .map(|p| commitment(p, None))
        .collect::<Result<Vec<_>>>()?;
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

    export_model(layout, &groups, dir, None)?;
    let id = spongefish::derive_session_id::<Shake128>(&akita_transcript::STANDALONE_SESSION_TAG);
    fs::write(dir.join("opening-session-id"), id.as_bytes())?;
    let preamble = [
        akita_transcript::PROTOCOL_TAG.as_slice(),
        BytesMsg(descriptor.as_slice()).encode().as_ref(),
    ]
    .concat();
    fs::write(dir.join("opening-preamble"), preamble)?;
    fs::write(dir.join("catalog.akita"), catalog.to_artifact_bytes()?)?;
    let mut matrix = BufWriter::new(File::create(dir.join("matrix"))?);
    for x in setup.expanded.shared_matrix().as_field_slice() {
        matrix.write_all(&x.to_canonical_u64().to_le_bytes())?;
    }
    matrix.flush()?;
    Ok(())
}

fn export_model(
    layout: &Layout,
    groups: &[CommittedGroup<F>],
    dir: &Path,
    input_range: Option<u32>,
) -> Result<()> {
    let segment = bind(layout, groups.to_vec(), input_range)?;
    fs::create_dir_all(dir)?;
    let mut binding = BufWriter::new(File::create(dir.join("binding"))?);
    let offsets = segment.write_cuda_binding(&mut binding)?;
    binding.flush()?;
    segment.write_cuda_arithmetic(BufWriter::new(File::create(dir.join("arithmetic"))?))?;
    segment.write_cuda_projections(BufWriter::new(File::create(dir.join("projections"))?))?;
    segment.write_cuda_nonlinear(BufWriter::new(File::create(dir.join("nonlinear"))?))?;
    let model_preamble = Segment::cuda_reduction_preamble();
    fs::write(dir.join("model-preamble"), model_preamble)?;
    layout.write_cuda_selector_layout_with_range(
        BufWriter::new(File::create(dir.join("selectors"))?),
        input_range,
    )?;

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
    let segment = bind(layout, groups, None)?;
    let mut out = BufWriter::new(File::create(output)?);
    super::artifact::write_statement(&mut out, layout, &segment, &catalog.to_artifact_bytes()?)?;
    out.flush()?;
    Ok(())
}

fn check_checkpoint_commitment(
    backend: &CpuBackend<F, fp64::ExtensionField>,
    catalog: &TrustedScheduleCatalog<Config>,
    reader: &mut impl Read,
    count: usize,
    expected: &CommittedGroup<F>,
    label: &str,
) -> Result<()> {
    let profile = expected.profile();
    let vars = profile.group.num_vars();
    let domain = 1_usize
        .checked_shl(u32::try_from(vars)?)
        .ok_or("checkpoint domain overflow")?;
    if count > domain {
        return Err("checkpoint exceeds its Akita domain".into());
    }
    let mut values: Vec<_> = super::words(reader, count)?
        .into_iter()
        .map(scalar)
        .collect();
    values.resize(domain, F::zero());
    let polynomial = DensePoly::from_field_evals(vars, values)?;
    let source = backend.import_source(vec![polynomial])?;
    let actual = backend.commit(catalog, &source, GroupContext::explicit(profile))?;
    if &actual.committed_group != expected {
        return Err(format!("{label} commitment differs from the checkpoint").into());
    }
    Ok(())
}

pub(super) fn chain_case(
    catalog_path: &Path,
    checkpoint_path: &Path,
    dir: &Path,
    count: usize,
    verify: bool,
) -> Result<()> {
    if !(1..=5).contains(&count) {
        return Err("expected one to five checkpoint layers".into());
    }
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let catalog =
        TrustedScheduleCatalog::<Config>::from_artifact_bytes(&fs::read(catalog_path)?, chunks)?;
    let first = catalog
        .rows()
        .enumerate()
        .min_by_key(|(_, row)| row.profiles().precommitteds.len())
        .ok_or("empty CUDA schedule catalog")?;
    let fresh = &first.1.profiles().precommitteds;
    if fresh.len() < 3 {
        return Err("missing Qwen input, weights or selectors".into());
    }
    let mut rows = vec![first];
    while rows.len() < count {
        let prior = rows.last().ok_or("missing first CUDA schedule")?.1;
        let carry = successor(prior.schedule())?;
        if carry.len() != 1 {
            return Err("expected one Akita carry with direct setup evaluation".into());
        }
        let mut wanted = vec![carry[0].descriptor(), prior.profiles().final_group];
        wanted.extend_from_slice(&fresh[1..]);
        let mut matches = catalog
            .rows()
            .enumerate()
            .filter(|(_, row)| row.profiles().precommitteds == wanted);
        let next = matches
            .next()
            .ok_or("missing matching CUDA carry schedule")?;
        if matches.next().is_some() {
            return Err("ambiguous CUDA carry schedule".into());
        }
        validate_carried_root(prior.schedule(), next.1.schedule())?;
        rows.push(next);
    }
    let shapes = rows
        .iter()
        .map(|(_, row)| row.profiles().opening_layout())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let vars = shapes.iter().map(|x| x.max_num_vars()).max().unwrap();
    let groups = shapes
        .iter()
        .map(|x| x.num_total_polynomials())
        .max()
        .unwrap();
    let scheme = AkitaCommitmentScheme::new(catalog.clone());
    let setup = scheme.setup_prover(vars, groups)?;
    let mut domain = b"atlas/forward-segment/akita-chain/v1qwen3/q10/cuda-chain/v2".to_vec();
    word(&mut domain, count)?;
    let mut checkpoint = BufReader::new(File::open(checkpoint_path)?);
    let mut opening = Vec::new();
    if verify {
        for i in 0..count {
            opening.extend(fs::read(dir.join(i.to_string()).join("opening"))?);
        }
    } else {
        fs::create_dir_all(dir)?;
        if std::env::var_os("QWEN_CUDA_MATRIX_SEED").is_some() {
            let desc = setup.expanded.descriptor();
            let mut seed = BufWriter::new(File::create(dir.join("matrix-seed"))?);
            word(&mut seed, desc.num_field_elements)?;
            seed.write_all(&desc.setup_seed.to_canonical_bytes())?;
            seed.flush()?;
        } else {
            let mut matrix = BufWriter::new(File::create(dir.join("matrix"))?);
            for x in setup.expanded.shared_matrix().as_field_slice() {
                matrix.write_all(&x.to_canonical_u64().to_le_bytes())?;
            }
            matrix.flush()?;
        }
    }
    let verifier = verify
        .then(|| {
            scheme
                .setup_verifier(&setup)
                .and_then(|s| scheme.verifier(s))
        })
        .transpose()?;
    let backend = verify
        .then(|| CpuBackend::new(setup.expanded.clone()))
        .transpose()?;
    let mut chain = verifier
        .as_ref()
        .map(|v| v.opening_chain(&opening, &domain, SetupPolicy::Check(None)));
    let mut boundary = None;
    let mut dimensions = None;
    let mut input_range = None;
    for (i, (&(index, row), shape)) in rows.iter().zip(&shapes).enumerate() {
        let mut layout = super::chain::read_layout(&mut checkpoint)?;
        if dimensions
            .replace((layout.tokens, layout.hidden))
            .is_some_and(|previous| previous != (layout.tokens, layout.hidden))
        {
            return Err("CUDA checkpoint layer boundary shape differs".into());
        }
        let (sizes, _) = layout.registered_layout([0, 1, 2])?;
        if std::env::var_os("QWEN_VIRTUAL_PROJECTIONS").is_some() {
            let start = checkpoint.stream_position()?;
            if i == 0 {
                checkpoint.seek_relative(i64::try_from(
                    sizes[0].checked_mul(8).ok_or("input size overflow")?,
                )?)?;
            }
            layout.certify_virtual_projections(&super::words(&mut checkpoint, sizes[1])?)?;
            checkpoint.seek(std::io::SeekFrom::Start(start))?;
        }
        let words = sizes[1]
            .checked_add(if i == 0 { sizes[0] } else { 0 })
            .and_then(|n| n.checked_mul(8))
            .ok_or("checkpoint layer size overflow")?;
        if !verify {
            checkpoint.seek_relative(i64::try_from(words)?)?;
        }
        let stage = dir.join(i.to_string());
        let profiles = row
            .profiles()
            .precommitteds
            .iter()
            .skip(usize::from(i > 0))
            .chain([&row.profiles().final_group]);
        if verify {
            let payload = fs::read(stage.join("payload"))?;
            let mut rest = payload.as_slice();
            let fresh = profiles
                .map(|p| commitment(*p, Some(&mut rest)))
                .collect::<Result<Vec<_>>>()?;
            if !rest.is_empty() {
                return Err("extra bytes in CUDA layer commitment payload".into());
            }
            let backend = backend
                .as_ref()
                .ok_or("missing checkpoint commitment backend")?;
            if i == 0 {
                check_checkpoint_commitment(
                    backend,
                    &catalog,
                    &mut checkpoint,
                    sizes[0],
                    &fresh[0],
                    "initial hidden state",
                )?;
            }
            check_checkpoint_commitment(
                backend,
                &catalog,
                &mut checkpoint,
                sizes[1],
                &fresh[1],
                &format!("layer {} weight", i + 1),
            )?;
            if let Some(prior) = &boundary {
                if &fresh[0] != prior {
                    return Err(
                        "CUDA layer input differs from the preceding output commitment".into(),
                    );
                }
            }
            boundary = fresh.last().cloned();
            let segment = bind(&layout, fresh, input_range)?;
            let evaluations = segment.verify_compact(&fs::read(stage.join("reductions"))?)?;
            let statement = akita::statement(&segment, row.selection(), evaluations)?;
            if i + 1 == count {
                chain
                    .take()
                    .ok_or("missing CUDA verifier")?
                    .close(statement)?;
            } else {
                chain
                    .as_mut()
                    .ok_or("missing CUDA verifier")?
                    .fold(statement, rows[i + 1].1.selection())?;
            }
        } else {
            let fresh = profiles
                .map(|p| commitment(*p, None))
                .collect::<Result<Vec<_>>>()?;
            export_model(&layout, &fresh, &stage, input_range)?;
            let (grinding, mut descriptor) = transcript_instance_descriptor::<F, Config>(
                setup.expanded.descriptor(),
                shape,
                row.selection(),
                row.schedule(),
                BasisMode::Lagrange,
                None,
            )?;
            if grinding.runs().iter().any(|x| {
                matches!(x.site(), GrindingSite::SumcheckRound { .. }) && x.grind_bits() != 0
            }) {
                return Err("CUDA opening requires the sumcheck-round-no-Pow policy".into());
            }
            let mut prefix = Vec::new();
            if i + 1 < count {
                descriptor.extend_from_slice(CARRIED_ROOT_TAG);
                let group = commitment(successor(row.schedule())?[0].descriptor(), None)?;
                prefix.extend_from_slice(&akita_transcript::COMMITMENT_DIGEST_TAG);
                group.serialize_with_mode(&mut prefix, Compress::No)?;
                prefix.truncate(
                    prefix.len()
                        - group
                            .profile()
                            .outer_compression_plan()?
                            .terminal_coefficients()
                            * 8,
                );
            }
            let mut preamble = Vec::new();
            if i == 0 {
                let session = spongefish::derive_session_id::<Shake128>(
                    &akita_transcript::STANDALONE_SESSION_TAG,
                );
                preamble.extend_from_slice(session.as_bytes());
                preamble.extend_from_slice(BytesMsg(&domain).encode().as_ref());
            }
            preamble.extend_from_slice(&akita_transcript::PROTOCOL_TAG);
            preamble.extend_from_slice(BytesMsg(descriptor.as_slice()).encode().as_ref());
            if preamble.len() % 8 != 0 {
                return Err("unaligned CUDA chain preamble".into());
            }
            fs::write(stage.join("opening-preamble"), preamble)?;
            fs::write(stage.join("carry-prefix"), prefix)?;
            fs::write(stage.join("row"), index.to_string())?;
        }
        input_range = Some(layout.activation_bits);
    }
    if checkpoint.stream_position()? != checkpoint.get_ref().metadata()?.len() {
        return Err("CUDA chain checkpoint length differs from the selected layer count".into());
    }
    if verify {
        println!("verified CUDA Qwen proof for {count} layers");
    }
    Ok(())
}
