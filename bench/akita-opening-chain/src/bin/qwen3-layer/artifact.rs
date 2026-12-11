use std::{
    fs::{self, OpenOptions},
    io::{BufWriter, Read, Write},
    path::Path,
};

use akita_config::TrustedScheduleCatalog;
use akita_fold_check::segment::{
    akita::{self, Config, Proof, Prover},
    qwen::Layout,
    Result, Segment,
};
use akita_params::ChunkedWitnessCfg;
use akita_serialization::{AkitaDeserialize, AkitaSerialize};
use akita_types::CommittedGroup;

use super::words;

pub fn layout(reader: &mut impl Read, compact_nonlinear: bool, reuse_exponent_quotient: bool, mlp_q8: bool, mixed: bool) -> Result<Layout> {
    let dims = words(reader, 12)?;
    let gated_bits = if compact_nonlinear { words(reader, 1)?[0].try_into()? } else { 30 };
    let dim = |i: usize| usize::try_from(dims[i]);
    let heads = dim(2)?;
    let attention_windows = if mixed {
        if !(1..=256).contains(&heads) {
            return Err("invalid mixed-window head count".into());
        }
        words(reader, heads)?.into_iter().map(usize::try_from).collect::<std::result::Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    let rotary = dim(0)?
        .checked_mul(dim(4)? / 2)
        .ok_or("rotary data size overflow")?;
    Ok(Layout {
        virtual_projections: false,
        compact_nonlinear,
        reuse_exponent_quotient,
        gated_bits,
        mlp_q8,
        attention_windows,
        tokens: dim(0)?,
        hidden: dim(1)?,
        heads,
        kv_heads: dim(3)?,
        head_width: dim(4)?,
        intermediate: dim(5)?,
        activation_bits: dims[6].try_into()?,
        weight_bits: dims[7].try_into()?,
        epsilon: dims[8],
        exponent_shift: dims[9].try_into()?,
        qk_gain_bits: [dims[10].try_into()?, dims[11].try_into()?],
        cos: words(reader, rotary)?,
        sin: words(reader, rotary)?,
        exp: words(reader, 4096)?,
        silu: words(reader, if compact_nonlinear { 513 } else { 32769 })?,
    })
}

pub fn save(
    statement_path: &Path,
    proof_path: &Path,
    layout: &Layout,
    segment: &Segment,
    artifact: &[u8],
    proof: &Proof,
) -> Result<()> {
    let mut statement = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(statement_path)?,
    );
    write_statement(&mut statement, layout, segment, artifact)?;
    statement.flush()?;

    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(proof_path)?,
    );
    out.write_all(b"QW18PROF")?;
    out.write_all(&u64::try_from(proof.reductions.len())?.to_le_bytes())?;
    out.write_all(&proof.reductions)?;
    out.write_all(&proof.opening)?;
    out.flush()?;
    Ok(())
}

pub fn write_statement(
    mut statement: impl Write,
    layout: &Layout,
    segment: &Segment,
    artifact: &[u8],
) -> Result<()> {
    statement.write_all(if !layout.attention_windows.is_empty() {
        b"QW20PUBL"
    } else if layout.mlp_q8 {
        b"QW19PUBL"
    } else if layout.reuse_exponent_quotient {
        b"QW18PUBL"
    } else if layout.compact_nonlinear {
        b"QW17PUBL"
    } else {
        b"QW16PUBL"
    })?;
    for dim in [
        layout.tokens as i64,
        layout.hidden as i64,
        layout.heads as i64,
        layout.kv_heads as i64,
        layout.head_width as i64,
        layout.intermediate as i64,
        i64::from(layout.activation_bits),
        i64::from(layout.weight_bits),
        layout.epsilon,
        i64::from(layout.exponent_shift),
        i64::from(layout.qk_gain_bits[0]),
        i64::from(layout.qk_gain_bits[1]),
    ]
    .into_iter()
    .chain(layout.compact_nonlinear.then_some(i64::from(layout.gated_bits)))
    .chain(layout.attention_windows.iter().map(|&width| width as i64))
    .chain(
        layout
            .cos
            .iter()
            .chain(&layout.sin)
            .chain(&layout.exp)
            .chain(&layout.silu)
            .copied(),
    ) {
        statement.write_all(&dim.to_le_bytes())?;
    }
    for &count in &segment.partitions {
        statement.write_all(&(count as u64).to_le_bytes())?;
    }
    statement.write_all(&(segment.selectors.len() as u64).to_le_bytes())?;
    for group in segment.groups.iter().chain(&segment.selectors) {
        group.serialize_compressed(&mut statement)?;
    }
    statement.write_all(artifact)?;
    Ok(())
}

pub fn verify(bytes: &[u8], proof_path: &Path) -> Result<()> {
    let (mut statement, compact, reuse, mlp_q8, mixed) = if let Some(data) = bytes.strip_prefix(b"QW20PUBL") {
        (data, true, true, false, true)
    } else if let Some(data) = bytes.strip_prefix(b"QW19PUBL") {
        (data, true, true, true, false)
    } else if let Some(data) = bytes.strip_prefix(b"QW18PUBL") {
        (data, true, true, false, false)
    } else if let Some(data) = bytes.strip_prefix(b"QW17PUBL") {
        (data, true, false, false, false)
    } else {
        (bytes.strip_prefix(b"QW16PUBL").ok_or("invalid public statement format")?, false, false, false, false)
    };
    let layout = layout(&mut statement, compact, reuse, mlp_q8, mixed)?;
    let partitions: Vec<_> = words(&mut statement, 3)?
        .into_iter()
        .map(usize::try_from)
        .collect::<std::result::Result<_, _>>()?;
    if partitions != [1, 1, 1] {
        return Err("invalid public statement partitions".into());
    }
    let count = partitions.len();
    let [selectors]: [i64; 1] = words(&mut statement, 1)?
        .try_into()
        .map_err(|_| "missing selector count")?;
    let selectors = usize::try_from(selectors)?;
    if selectors == 0
        || count
            .checked_add(selectors)
            .is_none_or(|n| n > statement.len())
    {
        return Err("invalid public statement group count".into());
    }
    let mut commitments: Vec<CommittedGroup<_>> = (0..count + selectors)
        .map(|_| CommittedGroup::deserialize_compressed(&mut statement, &()))
        .collect::<std::result::Result<_, _>>()?;
    let selectors = commitments.split_off(count);
    let catalog = TrustedScheduleCatalog::<Config>::from_artifact_bytes(
        statement,
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    let mut rows = catalog.rows();
    let row = rows.next().ok_or("missing proof schedule")?;
    if rows.next().is_some() {
        return Err("expected a single proof schedule".into());
    }
    let selection = row.selection();
    let capacity = row.profiles().opening_layout()?;
    drop(rows);
    let verifier = Prover::setup(
        catalog,
        capacity.max_num_vars(),
        capacity.num_total_polynomials(),
    )?
    .verifier()?;
    let weight = layout.trusted_registration(commitments[1].clone())?;
    let segment = layout
        .compile_registered([0, 1, 2], &weight)?
        .bind_sharded(commitments, partitions, selectors)?;
    let bytes = fs::read(proof_path)?;
    let (proof, version) = parse_proof(&bytes)?;
    match version {
        ProofVersion::Legacy => akita::verify_legacy(&verifier, &segment, selection, &proof),
        ProofVersion::UnbatchedCompact => {
            akita::verify_unbatched_compact(&verifier, &segment, selection, &proof)
        }
        ProofVersion::Batched => akita::verify(&verifier, &segment, selection, &proof),
    }
}

enum ProofVersion {
    Legacy,
    UnbatchedCompact,
    Batched,
}

fn parse_proof(bytes: &[u8]) -> Result<(Proof, ProofVersion)> {
    let header = bytes.get(..16).ok_or("truncated Qwen3 proof header")?;
    let version = match &header[..8] {
        b"QW16PROF" => ProofVersion::Legacy,
        b"QW17PROF" => ProofVersion::UnbatchedCompact,
        b"QW18PROF" => ProofVersion::Batched,
        _ => return Err("invalid Qwen3 proof format".into()),
    };
    let reductions = usize::try_from(u64::from_le_bytes(header[8..16].try_into()?))?;
    let (reductions, opening) = bytes[16..]
        .split_at_checked(reductions)
        .ok_or("truncated Qwen3 reductions")?;
    Ok((
        Proof {
            reductions: reductions.to_vec(),
            opening: opening.to_vec(),
        },
        version,
    ))
}
