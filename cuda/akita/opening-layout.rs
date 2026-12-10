// Compile static witness and RHS layout from the admitted Akita planner.
use akita_config::{
    RecursiveCommitmentConfig, derive_transcript_grinding_plan, proof_optimized::fp64,
};
use akita_params::layout::setup_projection::SetupProjectionGroupGeometry;
use akita_params::{
    ChunkedWitnessCfg, GrindingSite, OpeningClaimsLayout, PolynomialGroupLayout,
    RelationQuotientPlan, RelationRowFamily, RelationWitnessGeometry, ScheduleLookupKey,
    SetupProjectionGeometry, WitnessLayout,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_serialization::AkitaSerialize;
use std::{
    env,
    error::Error,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const FIELD_BITS: u32 = 64;
const EXTENSION_DEGREE: usize = 2;

fn write_layout<
    Config: akita_config::CommitmentConfig<Field = fp64::Field, ExtField = fp64::ExtensionField>,
>(
    checkout: &Path,
    path: &Path,
    variables: usize,
    onehot: bool,
) -> Result<()> {
    let family = Config::schedule_family_name();
    let catalog = fs::read(checkout.join(format!("artifacts/schedules/{family}.aks")))?;
    let scheme = AkitaCommitmentScheme::<Config>::from_schedule_artifact(
        &catalog,
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    let root = OpeningClaimsLayout::new(variables, 1)?;
    let key = ScheduleLookupKey::single(root.root_final_group_layout()?);
    let schedule = scheme.schedules().resolve_key(&key)?.schedule();
    let grinding = derive_transcript_grinding_plan::<Config>(schedule, &root, None)?;
    let work = |site| {
        grinding
            .runs()
            .iter()
            .find(|run| run.site() == site)
            .map(|run| run.grind_bits())
            .unwrap_or(0)
    };
    let mut output = BufWriter::new(File::create(path)?);
    let levels = std::iter::once(&schedule.root).chain(&schedule.recursive_folds);
    writeln!(
        output,
        "AKOPENINGLAYOUT{} {} {}",
        if onehot { 4 } else { 3 },
        variables,
        1 + schedule.recursive_folds.len()
    )?;
    if onehot {
        writeln!(output, "onehot 16")?;
    }
    let mut previous_rounds = variables;
    for (level_index, fold) in levels.enumerate() {
        let level = u32::try_from(level_index)?;
        let params = &fold.params;
        let layout = if level == 0 {
            root.clone()
        } else {
            params
                .opening_layout_for_final_group(PolynomialGroupLayout::singleton(previous_rounds))?
        };
        let successor = schedule.recursive_folds.get(level_index);
        let next_degree =
            successor.map_or_else(|| schedule.terminal.d_a(), |step| step.params.d_a());
        let address = params.relation_address_geometry(
            &layout,
            EXTENSION_DEGREE,
            next_degree,
            fold.output_witness_len,
        )?;
        let relation = RelationWitnessGeometry::for_level(params, &layout, EXTENSION_DEGREE)?;
        let witness = WitnessLayout::new(
            params,
            &layout,
            &relation,
            params.witness_chunk.num_chunks,
            RelationQuotientPlan::for_field_bits(params, FIELD_BITS)?,
        )?;
        witness.validate_internal_ranges()?;
        if witness.live_coeff_len() != fold.output_witness_len
            || params.witness_chunk.num_chunks != 1
        {
            return Err("schedule differs from the non-chunked CUDA witness layout".into());
        }
        let rhs = relation.rhs_layout();
        let rows = rhs.row_families()?;
        let compressed = params.payload_mode.is_compressed();
        let quotient = witness.quotient_depth().unwrap_or(0);
        let compression_count = witness.compression_layers().len();
        previous_rounds = address.relation_point_variable_count();
        writeln!(
            output,
            "level {level} {} {} {} {} {} {previous_rounds} {} {} {} {} {} {} {}",
            layout.num_groups(),
            witness.live_coeff_len(),
            params.witness_log_basis(),
            params.open().digits.log_basis,
            params.relation_row_index_num_vars(&layout)?,
            address.relation_coefficient_variable_count(),
            rows.len(),
            quotient,
            compression_count,
            rhs.n_d,
            rhs.d_ring_dimension,
            params
                .opening_payload_geometry()?
                .transmitted_coefficients(),
        )?;
        writeln!(
            output,
            "work {} {} {} {} {} {} {} {} {} {} {} {} {}",
            work(GrindingSite::ExtensionOpeningPoint { level }),
            work(GrindingSite::ExtensionOpeningClaimBatch { level }),
            work(GrindingSite::EvaluationBatch { level }),
            work(GrindingSite::FoldChallengeWork { level }),
            work(GrindingSite::RingSwitchAlpha { level }),
            work(GrindingSite::Tau0Point { level }),
            work(GrindingSite::Tau1Point { level }),
            work(GrindingSite::Stage1InterstageBatch { level, stage: 0 }),
            work(GrindingSite::Stage1InterstageBatch { level, stage: 1 }),
            work(GrindingSite::L2SubclaimBatch { level }),
            work(GrindingSite::L2NormMerge { level }),
            work(GrindingSite::L2VirtualBatch { level }),
            work(GrindingSite::Stage2Batch { level }),
        )?;
        writeln!(
            output,
            "compression_work {}",
            work(GrindingSite::CompressionBinary { level })
        )?;
        let mut setup_groups = Vec::with_capacity(layout.num_groups());
        let mut d_columns = 0usize;
        for group in 0..layout.num_groups() {
            let group_params = params.group_params_geometry(&layout, group)?;
            let dims = params.group_role_dims_geometry(&layout, group)?;
            let claims = layout.group_layout(group)?.num_polynomials();
            let unit = witness.unit(group, 0)?;
            let a = group_params.num_live_blocks();
            let e = relation
                .group_opening_geometry(group)?
                .physical_coefficient_width();
            let family = group_params.fold_challenge_family()?;
            let sparse = family.config();
            let draws = claims.checked_mul(a).ok_or("sparse draw count overflow")?;
            let stream = family.stream(draws)?;
            let rejection = family.rejection();
            let (low, high) = akita_params::sis::balanced_digit_representable_bounds(
                group_params.log_basis_open(),
                group_params.num_digits_fold(),
            );
            let norm = match group_params.inner_commit_matrix_params().security_route() {
                akita_params::InnerCommitSecurityRoute::L2 {
                    response_l2_sq_cap, ..
                } => Some(response_l2_sq_cap),
                _ => None,
            };
            writeln!(
                output,
                "group {group} {claims} {a} {e} {} {} {} {} {} {} {} {} {} {} {}",
                dims.d_a(),
                dims.d_b(),
                group_params.num_positions_per_block(),
                group_params.a_rows_len(),
                group_params.b_rows_len(),
                group_params.num_digits_inner(),
                group_params.log_basis_inner(),
                group_params.num_digits_open(),
                group_params.log_basis_open(),
                group_params.num_digits_outer(),
                group_params.log_basis_outer(),
            )?;
            writeln!(
                output,
                "fold {} {} {} {} {draws} {} {} {} {low} {high} {} {} {}",
                family.ring_d(),
                sparse.count_pm1,
                sparse.count_pm2,
                group_params.num_digits_fold(),
                stream.candidates(),
                stream.candidate_bits(),
                rejection.map_or(0, |value| value.threshold),
                u8::from(norm.is_some()),
                norm.unwrap_or(0) as u64,
                (norm.unwrap_or(0) >> 64) as u64,
            )?;
            let slices = akita_params::CommitmentSliceGeometry::try_new(
                group_params.outer_slice_count(),
                a,
                claims,
                group_params.a_rows_len(),
                group_params.num_digits_outer(),
                dims.d_a(),
                dims.d_b(),
            )?;
            writeln!(
                output,
                "slices {} {}",
                slices.block_ranges().len(),
                slices.physical_input_width()
            )?;
            setup_groups.push(SetupProjectionGroupGeometry {
                role_dims: dims,
                a_rows: group_params.a_rows_len(),
                a_cols: group_params.a_col_len(),
                b_rows: group_params.b_rows_len(),
                b_cols: slices.physical_input_width(),
            });
            d_columns = d_columns
                .checked_add(unit.e_range().len() / rhs.d_ring_dimension)
                .ok_or("setup D column count overflow")?;
            for range in slices.block_ranges() {
                writeln!(output, "{} {}", range.start, range.end)?;
            }
            let point_vars = layout.group_layout(group)?.num_vars();
            let final_group = group + 1 == layout.num_groups();
            let logical_len = if final_group {
                fold.input_witness_len
            } else {
                1usize
                    .checked_shl(u32::try_from(point_vars)?)
                    .ok_or("setup prefix length overflow")?
            };
            let tensor = level != 0
                && final_group
                && params.source_encoding
                    == akita_params::CommittedSourceEncoding::TensorSubfieldProjection {
                        extension_degree: 2,
                    };
            writeln!(
                output,
                "source {point_vars} {logical_len} {}",
                u8::from(tensor)
            )?;
            for (name, range) in [
                ("z", unit.z_range()),
                ("e", unit.e_range()),
                ("t", unit.t_range()),
            ] {
                writeln!(output, "{name} {} {}", range.start, range.len())?;
            }
        }
        for (index, row) in rows.iter().enumerate() {
            let width = row.geometry().physical_coefficient_width();
            let (kind, group, index_a, index_b) = match *row {
                RelationRowFamily::Consistency { group_index, .. } => {
                    ("consistency", group_index, 0, 0)
                }
                RelationRowFamily::Inner {
                    group_index, row, ..
                } => ("a", group_index, row, 0),
                RelationRowFamily::Outer {
                    group_index,
                    slice_index,
                    physical_row,
                    ..
                } => ("b", group_index, slice_index, physical_row),
                RelationRowFamily::Opening { row, .. } => ("d", 0, row, 0),
                RelationRowFamily::CompressionF {
                    group_index,
                    map_index,
                    ..
                } => ("f", group_index, map_index, 0),
                RelationRowFamily::CompressionH { map_index, .. } => ("h", 0, map_index, 0),
            };
            let range = witness
                .r_rows()
                .get(index)
                .map(|row| row.range())
                .unwrap_or(0..0);
            writeln!(
                output,
                "row {kind} {group} {index_a} {index_b} {width} {} {}",
                range.start,
                range.len()
            )?;
        }
        if compressed {
            for layer in witness.compression_layers() {
                for (group, span) in layer.f_spans() {
                    let range = span.range();
                    writeln!(
                        output,
                        "f {} {group} {} {} {}",
                        layer.map_index(),
                        range.start,
                        range.len(),
                        span.map().real_digit_count()
                    )?;
                }
                let span = layer.h_span();
                let range = span.range();
                writeln!(
                    output,
                    "h {} {} {} {}",
                    layer.map_index(),
                    range.start,
                    range.len(),
                    span.map().real_digit_count()
                )?;
            }
        }
        if let Some(prefix) = successor.and_then(|step| step.incoming_setup_prefix()) {
            let slot = prefix.slot_id().ok_or("missing setup-prefix slot ID")?;
            let prefix_len = slot.n_prefix()?;
            let geometry = SetupProjectionGeometry::from_groups(
                address.role_dims(),
                rhs.n_d,
                d_columns,
                &setup_groups,
            )?;
            let mut encoded = Vec::new();
            slot.serialize_compressed(&mut encoded)?;
            write!(
                output,
                "setup {prefix_len} {} {} {}",
                geometry.base_ring_dim(),
                geometry.required(),
                encoded.len()
            )?;
            for byte in encoded {
                write!(output, " {byte}")?;
            }
            writeln!(output)?;
        } else {
            writeln!(output, "setup 0 0 0 0")?;
        }
    }

    let terminal = &schedule.terminal;
    let family = terminal.fold_challenge_family()?;
    let group = terminal
        .response_shape
        .layout
        .groups
        .first()
        .ok_or("missing terminal group")?;
    let draws = terminal.blocks.live_blocks;
    let stream = family.stream(draws)?;
    let sparse = family.config();
    let rejection = family.rejection();
    let level = u32::try_from(1 + schedule.recursive_folds.len())?;
    let norm = terminal.response_l2_sq_cap();
    let cap = group.z_linf_cap.unwrap_or(i16::MAX as u128);
    let rice_width = akita_params::golomb_rice_zigzag_width(cap);
    writeln!(
        output,
        "terminal {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
        terminal.input_witness_len,
        terminal.d_a(),
        terminal.blocks.positions_per_block,
        draws,
        terminal.inner.digits.num_digits,
        terminal.inner.digits.log_basis,
        group.e_field_elems,
        group.t_field_elems,
        group.z_coords,
        cap,
        rice_width,
        group.z_rice_low_bits,
        group.z_payload_bytes,
        sparse.count_pm1,
        sparse.count_pm2,
        stream.candidates(),
        stream.candidate_bits(),
        rejection.map_or(0, |value| value.threshold),
        work(GrindingSite::ExtensionOpeningPoint { level }),
        work(GrindingSite::FoldChallengeWork { level }),
        previous_rounds,
    )?;
    writeln!(
        output,
        "norm {} {} {}",
        u8::from(norm.is_some()),
        norm.unwrap_or(0) as u64,
        (norm.unwrap_or(0) >> 64) as u64
    )?;
    output.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let mode = args.get(3).and_then(|value| value.to_str());
    if args.len() != 3 && !(args.len() == 4 && matches!(mode, Some("onehot" | "matched-dense"))) {
        return Err("expected CHECKOUT OUTPUT VARIABLES [onehot|matched-dense]".into());
    }
    let variables = args[2].to_str().ok_or("invalid variables")?.parse()?;
    if mode == Some("onehot") {
        write_layout::<fp64::OneHot>(Path::new(&args[0]), Path::new(&args[1]), variables, true)
    } else if mode == Some("matched-dense") {
        write_layout::<fp64::Dense>(Path::new(&args[0]), Path::new(&args[1]), variables, false)
    } else {
        write_layout::<RecursiveCommitmentConfig<fp64::Dense>>(
            Path::new(&args[0]),
            Path::new(&args[1]),
            variables,
            false,
        )
    }
}
