// Compiled by export-commitment.py against Akita's pinned public crates.
use akita_config::{CommitmentConfig, RecursiveCommitmentConfig, proof_optimized::fp64};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_params::{
    ChunkedWitnessCfg, CommitmentPayloadMode, GroupCommitPhaseParams, OpeningClaimsLayout,
    RingRelationMode, ScheduleLookupKey, TerminalFoldParams,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_transcript::{
    ProtocolSiteId, ext_challenges, new_prover_channel, send_field_digest, send_field_group,
};
use jolt_field::CanonicalEncoding;
use jolt_transcript::ProverTranscript;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

type F = fp64::Field;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Matrix = [usize; 3]; // ring dimension, rows, columns

struct Case {
    matrix_a: Matrix,
    matrix_b: Matrix,
    blocks: usize,
    positions: usize,
    digits_a: [usize; 2],
    digits_b: [usize; 2],
    packed: u32,
    tensor: bool,
    live: usize,
    slices: Vec<[usize; 2]>,
    compression: Vec<(Matrix, bool)>,
    source: Vec<F>,
    expected: Vec<F>,
}

impl Case {
    fn new(
        p: &GroupCommitPhaseParams,
        live: usize,
        packed: u32,
        tensor: bool,
        payload: CommitmentPayloadMode,
        relation: RingRelationMode,
    ) -> Result<Self> {
        let slices = p.derive_slice_geometry()?;
        let compression = if payload.is_compressed() {
            p.outer_compression_plan()?
                .maps()
                .iter()
                .map(|m| {
                    (
                        [m.ring_dimension(), m.output_rank(), m.input_width()],
                        relation == RingRelationMode::QuotientLift,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        assert_eq!(p.group.num_polynomials(), 1);
        Ok(Self {
            matrix_a: [
                p.inner.matrix.ring_dimension(),
                p.inner.matrix.output_rank(),
                p.blocks.positions_per_block * p.inner.digits.num_digits,
            ],
            matrix_b: [
                p.outer.matrix.ring_dimension(),
                p.outer.matrix.output_rank(),
                slices.physical_input_width(),
            ],
            blocks: p.blocks.live_blocks,
            positions: p.blocks.positions_per_block,
            digits_a: [p.inner.digits.num_digits, p.inner.digits.log_basis as usize],
            digits_b: [p.outer.digits.num_digits, p.outer.digits.log_basis as usize],
            packed,
            tensor,
            live,
            slices: slices
                .block_ranges()
                .iter()
                .map(|r| [r.start, r.end])
                .collect(),
            compression,
            source: Vec::new(),
            expected: Vec::new(),
        })
    }

    fn terminal(t: &TerminalFoldParams, packed: u32) -> Self {
        Self {
            matrix_a: [
                t.d_a(),
                t.inner.matrix.output_rank(),
                t.blocks.positions_per_block * t.inner.digits.num_digits,
            ],
            matrix_b: [0; 3],
            blocks: t.blocks.live_blocks,
            positions: t.blocks.positions_per_block,
            digits_a: [t.inner.digits.num_digits, t.inner.digits.log_basis as usize],
            digits_b: [0; 2],
            packed,
            tensor: true,
            live: t.input_witness_len,
            slices: Vec::new(),
            compression: Vec::new(),
            source: Vec::new(),
            expected: Vec::new(),
        }
    }

    fn setup_len(&self) -> usize {
        std::iter::once(self.matrix_a)
            .chain(std::iter::once(self.matrix_b))
            .chain(self.compression.iter().map(|(matrix, _)| *matrix))
            .map(|m| m.into_iter().product())
            .max()
            .unwrap()
    }

    fn write(&self, output: &mut impl Write) -> Result<()> {
        words(output, self.matrix_a)?;
        words(output, self.matrix_b)?;
        words(output, [self.blocks, self.positions])?;
        words(output, self.digits_a)?;
        words(output, self.digits_b)?;
        words(
            output,
            [
                self.packed as usize,
                self.tensor as usize,
                self.live,
                self.slices.len(),
                self.compression.len(),
                self.source.len(),
                self.expected.len(),
            ],
        )?;
        for slice in &self.slices {
            words(output, *slice)?;
        }
        for (matrix, quotient) in &self.compression {
            words(output, *matrix)?;
            words(output, [*quotient as usize])?;
        }
        fields(output, &self.source)?;
        fields(output, &self.expected)
    }
}

fn words(output: &mut impl Write, values: impl IntoIterator<Item = usize>) -> Result<()> {
    for value in values {
        output.write_all(&(value as u64).to_le_bytes())?;
    }
    Ok(())
}

fn fields(output: &mut impl Write, values: &[F]) -> Result<()> {
    for value in values {
        output.write_all(&value.to_u64_checked().unwrap().to_le_bytes())?;
    }
    Ok(())
}

fn write(path: &Path, matrix: &[F], cases: &[Case]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    let capacity = cases
        .iter()
        .map(Case::setup_len)
        .max()
        .ok_or("empty fixture")?;
    writer.write_all(b"AKCMT002")?;
    words(&mut writer, [capacity, matrix.len(), cases.len()])?;
    fields(&mut writer, matrix)?;
    for case in cases {
        case.write(&mut writer)?;
    }
    writer.flush()?;
    Ok(())
}

fn scheme<C: CommitmentConfig<Field = F, ExtField = fp64::ExtensionField> + 'static>(
    root: &Path,
    name: &str,
) -> Result<AkitaCommitmentScheme<C>> {
    let catalog = fs::read(root.join("artifacts/schedules").join(name))?;
    Ok(AkitaCommitmentScheme::from_schedule_artifact(
        &catalog,
        ChunkedWitnessCfg::default_non_chunked(),
    )?)
}

fn oracle(root: &Path, output: &Path) -> Result<()> {
    let scheme = scheme::<fp64::Dense>(root, "fp64_dense.aks")?;
    let n = 14;
    let setup = scheme.setup_prover(n, 1)?;
    let backend: CpuBackend<F, fp64::ExtensionField> = CpuBackend::new(setup.expanded.clone())?;
    let values: Vec<F> = (0..1usize << n)
        .map(|i| {
            let x = (i as u64).wrapping_mul(0x9e3779b97f4a7c15);
            F::from_u128_reduced(if i % 17 == 0 {
                u128::from(u64::MAX - 59)
            } else {
                x as u128
            })
        })
        .collect();
    let source = backend.import_source(vec![DensePoly::from_field_evals(n, &values)?])?;
    let committed = backend
        .commit(
            scheme.schedules(),
            &source,
            GroupContext::scheduler_without_precommitted_groups(),
        )?
        .committed_group;
    let mut case = Case::new(
        committed.profile(),
        values.len(),
        0,
        false,
        CommitmentPayloadMode::Compressed,
        RingRelationMode::QuotientLift,
    )?;
    case.source = values;
    case.expected = committed.rows().coeffs().to_vec();
    let matrix = setup.expanded.shared_matrix().as_field_slice();
    write(output, &matrix[..case.setup_len()], &[case])
}

fn workload(root: &Path, output: &Path) -> Result<()> {
    type Config = RecursiveCommitmentConfig<fp64::Dense>;
    let scheme = scheme::<Config>(root, "fp64_dense_recursive.aks")?;
    let layout = OpeningClaimsLayout::new(29, 1)?;
    let key = ScheduleLookupKey::single(layout.root_final_group_layout()?);
    let row = scheme.schedules().resolve_key(&key)?;
    let schedule = row.schedule();
    let root = &schedule.root;
    let mut cases = vec![Case::new(
        &root.params.own_group().profile,
        root.input_witness_len,
        0,
        false,
        CommitmentPayloadMode::Compressed,
        RingRelationMode::QuotientLift,
    )?];
    let mut packed = root.params.open().digits.log_basis;
    for fold in &schedule.recursive_folds {
        let p = &fold.params;
        cases.push(Case::new(
            &p.own_group().profile,
            fold.input_witness_len,
            packed,
            p.source_encoding
                == akita_params::CommittedSourceEncoding::TensorSubfieldProjection {
                    extension_degree: 2,
                },
            p.payload_mode,
            p.ring_relation_mode,
        )?);
        packed = p.open().digits.log_basis;
    }
    cases.push(Case::terminal(&schedule.terminal, packed));
    write(output, &[], &cases)
}

fn binding_oracle(output: &Path) -> Result<()> {
    let site = ProtocolSiteId {
        family: 1,
        invocation: 0,
        level: 0,
        stage: 0,
        round: 0,
        group: 0,
        limb: 0,
        detail: 0,
    };
    let cases = [
        (0usize, [0u32; 3], [1, 6, 2]),
        (0, [0; 3], [1, 17, 11]),
        (0, [3, 5, 0], [1, 31, 12]),
        (32, [0; 3], [0, 0, 0]),
        (32, [3, 0, 2], [1, 6, 2]),
    ];
    let payload: Vec<F> = (0..64)
        .map(|i| {
            let digit = (i * 5 + 3) % 8 - 4;
            if digit < 0 {
                -F::from_u128_reduced((-digit) as u128)
            } else {
                F::from_u128_reduced(digit as u128)
            }
        })
        .collect();
    let mut writer = BufWriter::new(File::create(output)?);
    writer.write_all(b"AKBND001")?;
    words(&mut writer, [cases.len()])?;
    for (tail, work, counts) in cases {
        let mut channel = new_prover_channel(b"cuda-commitment-handoff");
        channel.duplex_sponge_state = Default::default();
        let (prefix, suffix) = payload.split_at(payload.len() - tail);
        send_field_group(&mut channel, site, prefix)?;
        if !suffix.is_empty() {
            send_field_digest(&mut channel, site, suffix)?;
        }
        let mut challenges = Vec::new();
        for (bits, count) in work.into_iter().zip(counts) {
            if bits != 0 {
                channel.grind(bits)?;
            }
            if count != 0 {
                challenges.extend(ext_challenges::<fp64::ExtensionField, _>(
                    &mut channel,
                    site,
                    count,
                )?);
            }
        }
        challenges.extend(ext_challenges::<fp64::ExtensionField, _>(
            &mut channel,
            site,
            1,
        )?);
        words(
            &mut writer,
            [
                tail,
                work[0] as usize,
                work[1] as usize,
                work[2] as usize,
                counts[1],
                counts[2],
                channel.narg_string().len(),
            ],
        )?;
        writer.write_all(channel.narg_string())?;
        for challenge in challenges {
            fields(&mut writer, &challenge.coeffs)?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = args.next().ok_or("missing Akita checkout")?;
    let oracle_path = args.next().ok_or("missing oracle file path")?;
    let workload_path = args.next().ok_or("missing workload file path")?;
    oracle(Path::new(&root), Path::new(&oracle_path))?;
    let binding_path = args.next().ok_or("missing binding file path")?;
    workload(Path::new(&root), Path::new(&workload_path))?;
    binding_oracle(Path::new(&binding_path))
}
