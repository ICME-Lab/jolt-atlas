// Static planning only. Read the official catalog and admit the exact batched shape.
use akita_config::{
    policy_of, proof_optimized::fp64::Dense, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
use akita_schedules::{
    expanded_schedule_proof_bound, expanded_schedule_proof_estimate_bytes, ValidatedScheduleCatalog,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<Dense>(chunks);
    let single = TrustedScheduleCatalog::<Dense>::from_artifact_bytes(
        &std::fs::read("artifacts/schedules/fp64_dense.aks")?,
        chunks,
    )?;
    println!("log_n,columns,D,P,blocks_per_column,inner_digits,inner_rank,opening_width,root_next_coeffs,recursive_folds,proof_estimate,proof_bound");
    for n in [22, 20, 26, 28, 29, 30] {
        let layout = PolynomialGroupLayout::singleton(n);
        let key = ScheduleLookupKey::single(layout);
        let generated;
        let main = if let Ok(row) = single.resolve_key(&key) {
            row
        } else {
            let schedule = akita_planner::find_schedule(
                &key,
                Dense::committed_source_contract()?,
                &[],
                &policy,
                Dense::ring_challenge_config,
            )?
            .schedule;
            let profiles = CommittedGroupBatchProfile {
                final_group: schedule.root.params.final_group().profile,
                precommitteds: vec![],
            };
            generated = TrustedScheduleCatalog::<Dense>::new(
                ValidatedScheduleCatalog::try_new(
                    Dense::schedule_family_name(),
                    [(profiles, schedule)],
                    &policy,
                    Dense::ring_challenge_config,
                )?,
                chunks,
            )?;
            generated.resolve_key(&key)?
        };
        let p = main.profiles().final_group;
        let src = Dense::committed_source_contract()?;
        let producer = PrecommittedProducer::try_new(p, src)?;
        let sizes: &[usize] = if n == 22 {
            &[1, 4, 8, 16, 32, 64, 112, 128, 144]
        } else {
            &[1]
        };
        for &k in sizes {
            let attempt = || -> Result<()> {
                let req = GroupedGenerationRequest::new(layout, vec![producer.clone(); k - 1]);
                let key = req.key();
                let schedule = if k == 1 {
                    main.schedule().clone()
                } else {
                    akita_planner::find_adapted_schedule(
                        main,
                        &req,
                        src,
                        &policy,
                        Dense::ring_challenge_config,
                    )?
                    .schedule
                };
                let profiles = CommittedGroupBatchProfile {
                    final_group: p,
                    precommitteds: key.precommitteds.clone(),
                };
                let checked = TrustedScheduleCatalog::<Dense>::new(
                    ValidatedScheduleCatalog::try_new(
                        Dense::schedule_family_name(),
                        [(profiles, schedule)],
                        &policy,
                        Dense::ring_challenge_config,
                    )?,
                    chunks,
                )?;
                let s = checked.resolve_key(&key)?.schedule();
                let d = p.inner.matrix.ring_dimension();
                let width = s
                    .root
                    .params
                    .final_group()
                    .opening
                    .opening_method
                    .physical_coefficient_width(2, d)?;
                println!(
                    "{n},{k},{d},{},{},{},{},{width},{},{},{},{}",
                    p.blocks.positions_per_block,
                    p.blocks.live_blocks,
                    p.inner.digits.num_digits,
                    p.inner.matrix.output_rank(),
                    s.root.output_witness_len,
                    s.recursive_folds.len(),
                    expanded_schedule_proof_estimate_bytes(&key, s, &policy)?,
                    expanded_schedule_proof_bound(&key, s, &policy)?
                );
                Ok(())
            };
            if let Err(e) = attempt() {
                eprintln!("excluded n={n} k={k} {e}");
            }
        }
    }
    Ok(())
}
