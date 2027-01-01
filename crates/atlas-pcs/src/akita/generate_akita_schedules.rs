//! Regenerate the bundled `AtlasSigned2` Akita schedule catalog from the workspace root.
//! `cargo run -p atlas-pcs --features akita-schedule-generator --bin generate_akita_schedules --profile build-fast`

use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog, ValidatedScheduleCatalog};
use akita_params::{
    CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
};
use atlas_pcs::akita::{AtlasSigned2, ATLAS_SIGNED2_CHUNKING};
use rayon::prelude::*;
use std::{error::Error, fs, path::Path};

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let chunking = ATLAS_SIGNED2_CHUNKING;
    let policy = policy_of::<AtlasSigned2>(chunking);
    let source = AtlasSigned2::committed_source_contract()?;

    // Plan single-polynomial (`count = 1`) schedules across `num_vars = 10..=30`.
    // Arities below the planner's minimum feasible dimension are skipped automatically.
    let arities: Vec<usize> = (10..=30).collect();
    let planned: Vec<_> = arities
        .par_iter()
        .filter_map(|&num_vars| {
            let layout = PolynomialGroupLayout::singleton(num_vars);
            let key = ScheduleLookupKey::single(layout);
            match akita_planner::find_schedule(
                &key,
                source,
                &[],
                &policy,
                AtlasSigned2::ring_challenge_config,
            ) {
                Ok(plan) => {
                    let final_group = match GroupCommitPhaseParams::try_from_params(
                        layout,
                        &plan.schedule.root.params,
                    ) {
                        Ok(fg) => fg,
                        Err(e) => return Some(Err(Box::<dyn Error + Send + Sync>::from(e))),
                    };
                    eprintln!("  planned AtlasSigned2 nv={num_vars:2}");
                    Some(Ok((
                        CommittedGroupBatchProfile {
                            final_group,
                            precommitteds: Vec::new(),
                        },
                        plan.schedule,
                    )))
                }
                Err(err) if num_vars < 14 => {
                    eprintln!("  skipping AtlasSigned2 nv={num_vars:2}: {err}");
                    None
                }
                Err(err) => Some(Err(Box::<dyn Error + Send + Sync>::from(err))),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;

    let catalog = ValidatedScheduleCatalog::try_new(
        AtlasSigned2::schedule_family_name(),
        planned,
        &policy,
        AtlasSigned2::ring_challenge_config,
    )?;
    let bytes = catalog.to_artifact_bytes()?;
    TrustedScheduleCatalog::<AtlasSigned2>::from_artifact_bytes(&bytes, chunking)?;

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/akita/schedules/signed2.aks");
    fs::write(&path, &bytes)?;
    eprintln!("wrote {} ({} bytes)", path.display(), bytes.len());
    Ok(())
}
