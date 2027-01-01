//! Probe and generate certified Whiteout (Q64Ext2Profile) schedules for Qwen3-4B.
use akita_config::{policy_of, CommitmentConfig};
use akita_params::zk::{
    AdmittedZkSchedule, AkitaZkConfig, AkitaZkL2Input, AkitaZkL2Plan, ResidualGeometry,
    ZkOpeningSchedule, DEFAULT_PROJECTION_HONEST_ABORT_BITS,
};
use akita_params::{ChunkedWitnessCfg, FoldSchedule, PolynomialGroupLayout, ScheduleLookupKey};
use akita_planner::find_zk_schedule;
use akita_zk::{AkitaZkProfile, PadCommitmentParams, Q64Ext2Profile};
use jolt_field::CanonicalEncoding;
use jolt_zk::masking::PadLayout;
use qwen3_4b_proof::zk::schedule::ZkWord;
use qwen3_akita::F;

const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

fn plan_single(
    vars: usize,
    cfg: AkitaZkConfig,
) -> Result<FoldSchedule, Box<dyn std::error::Error>> {
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(vars, 1));
    let policy = policy_of::<ZkWord>(CHUNKS);
    let planned = find_zk_schedule(
        &key,
        ZkWord::committed_source_contract()?,
        &[],
        &policy,
        ZkWord::ring_challenge_config,
        ZkOpeningSchedule::from_config(cfg),
    )?;
    Ok(planned.schedule)
}

fn inspect_schedule(
    label: &str,
    groups: &[usize],
    cut: u32,
    resp_digits: u32,
    app_pads: usize,
    const_ops: usize,
) {
    let cfg = AkitaZkConfig::new(cut, resp_digits, 256).unwrap();
    let mut producers = Vec::new();
    for &v in &groups[..groups.len() - 1] {
        match plan_single(v, cfg) {
            Ok(s) => {
                let p = s.root.params.own_group().profile;
                eprintln!(
                    "  producer vars={v} OK: inner_d={}, inner_digits={}, blinding_cols={}",
                    p.inner.matrix.ring_dimension(),
                    p.inner.digits.num_digits,
                    p.blinding_cols
                );
                producers.push(s);
            }
            Err(e) => {
                eprintln!("[{label}] producer vars={v} cut={cut} D={resp_digits} ERR: {e}");
                return;
            }
        }
    }
    let last_v = *groups.last().unwrap();
    let key = ScheduleLookupKey {
        precommitteds: producers
            .iter()
            .map(|s| s.root.params.own_group().profile)
            .collect(),
        ..ScheduleLookupKey::single(PolynomialGroupLayout::new(last_v, 1))
    };
    let contract = ZkWord::committed_source_contract().unwrap();
    let pre_contracts = vec![contract; producers.len()];
    let policy = policy_of::<ZkWord>(CHUNKS);
    let planned = match find_zk_schedule(
        &key,
        contract,
        &pre_contracts,
        &policy,
        ZkWord::ring_challenge_config,
        ZkOpeningSchedule::from_config(cfg),
    ) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[{label}] joint cut={cut} D={resp_digits} ERR: {e}");
            return;
        }
    };
    let sched = &planned.schedule;
    eprintln!("=== [{label}] groups={groups:?} cut={cut} D={resp_digits} ===");
    eprintln!(
        "  root: out_len={}, folds={}",
        sched.root.output_witness_len,
        sched.recursive_folds.len()
    );
    for (i, f) in sched.recursive_folds.iter().enumerate() {
        let own = f.params.own_group().profile;
        eprintln!(
            "  fold {i}: out_len={}, inner_d={}, inner_rank={}, outer_rank={}, blocks={}, blinding_cols={}",
            f.output_witness_len,
            own.inner.matrix.ring_dimension(),
            own.inner.matrix.output_rank(),
            own.outer.matrix.output_rank(),
            own.blocks.live_blocks,
            own.blinding_cols
        );
    }
    let admitted = AdmittedZkSchedule::new(sched, contract, ZkWord::EXT_DEGREE).unwrap();
    let geom = ResidualGeometry::new(admitted, F::MODULUS_BITS).unwrap();
    let p = &geom.profile;
    let d = p.inner.matrix.ring_dimension();
    let block_cells = p.inner.matrix.input_width() * d;
    let pad_layout = PadLayout::new(app_pads, const_ops).unwrap();
    let pad_shape =
        PadCommitmentParams::new(Q64Ext2Profile::MODULUS_PROFILE, d, 2, &pad_layout).unwrap();
    let mut input = AkitaZkL2Input {
        modulus: Q64Ext2Profile::MODULUS_PROFILE,
        claim_extension_degree: Q64Ext2Profile::EXT_DEGREE,
        ring_dimension: Some(d),
        residual_witness_len: p.blocks.live_blocks * block_cells,
        residual_witness_abs_bound: 1 << (geom.witness_log_basis - 1),
        residual_block_count: p.blocks.live_blocks,
        residual_block_cells: block_cells,
        min_inner_rows: p.inner.matrix.output_rank() * d,
        outer_slices: 1,
        outer_digits: p.outer.digits.num_digits,
        outer_digit_abs_bound: 1 << (p.outer.digits.log_basis - 1),
        pad_cells: (pad_shape.pad_ring_cols + pad_shape.g_mask_cols) * d,
        operand_pad_cells: pad_shape.operand_pad_cols * d,
        projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
    };
    match AkitaZkL2Plan::select(&input) {
        Ok(up) => {
            input.pad_cells += p.blinding_cols.saturating_sub(up.residual_blinding_cols) * d;
            match AkitaZkL2Plan::select(&input) {
                Ok(plan) => {
                    eprintln!("  L2Plan OK! pads=({app_pads}, const={const_ops}) -> {plan:?}")
                }
                Err(e) => eprintln!("  L2Plan(2) ERR: {e}"),
            }
        }
        Err(e) => eprintln!("  L2Plan(1) ERR: {e}"),
    }
}

fn main() {
    for &cut in &[3, 4] {
        inspect_schedule("3-group", &[26, 30, 32], cut, 7, 10_000, 500);
    }
    inspect_schedule("5-group", &[10, 10, 26, 30, 32], 3, 7, 12_000, 500);
}
