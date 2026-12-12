use akita_config::{
    policy_of, proof_optimized::fp64::Dense, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_schedules::ValidatedScheduleCatalog;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<Dense>(chunks);
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(24, 3));
    let plan = qa_planner::find_schedule(
        &key,
        Dense::committed_source_contract()?,
        &[],
        &policy,
        Dense::ring_challenge_config,
    )?;
    let root = &plan.schedule.root;
    let g = root.params.final_group();
    let p = g.profile;
    let d = p.inner.matrix.ring_dimension();
    let pos = p.blocks.positions_per_block;
    let blocks = p.blocks.live_blocks;
    assert_eq!(d * pos * blocks, 1 << 24);
    let rounds = (d * pos).ilog2().saturating_sub(15);
    let width = g.opening.opening_method.physical_coefficient_width(2, d)?;
    let fields = 3 * blocks * width;
    let bytes = plan.estimate.estimated_proof_payload_bytes()?;
    let row = format!(
        "{d},{pos},{blocks},{rounds},{width},{fields},{},{},{},{},{},{},{},{},{}",
        p.inner.digits.num_digits,
        p.inner.matrix.output_rank(),
        p.outer.matrix.output_rank(),
        root.output_witness_len,
        plan.schedule.recursive_folds.len(),
        plan.estimate.estimated_num_setup_field_elements,
        bytes,
        plan.estimate.estimated_root_direct_payload_bytes,
        plan.estimate.selected_offload_edges
    );
    let profiles = CommittedGroupBatchProfile {
        final_group: p,
        precommitteds: vec![],
    };
    let catalog = TrustedScheduleCatalog::<Dense>::new(
        ValidatedScheduleCatalog::try_new(
            Dense::schedule_family_name(),
            [(profiles, plan.schedule)],
            &policy,
            Dense::ring_challenge_config,
        )?,
        chunks,
    )?;
    catalog.resolve_key(&key)?;
    println!("{row}");
    Ok(())
}
