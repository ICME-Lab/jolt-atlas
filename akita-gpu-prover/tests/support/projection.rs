use super::*;

#[test]
fn first_query_of_real_checkpoint_closes_against_akita() {
    use crate::Executor;
    use jolt_akita::{AkitaChunkProfile, AkitaScheduleArtifacts};
    use std::path::Path;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3-tiny");
    let public = Checkpoint::load(&root).unwrap();
    let tokens = [17, 42, 29, 784, 3, 0, 1023];
    let query = Query::new(&public, &tokens).unwrap();
    let artifacts =
        AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
    let (pk, vk) = query.setup(artifacts).unwrap();
    let gpu = Executor::new(Checkpoint::load(&root).unwrap()).unwrap();
    let mut proof = None;
    gpu.trace(&tokens, &[6], |segment| {
        if segment.layer == 0 {
            proof = Some(QueryProver::new(segment.device)?.prove(&pk, &query, &segment)?);
        }
        Ok(())
    })
    .unwrap();
    let mut proof = proof.unwrap();
    query.verify(&vk, &proof).unwrap();
    let changed = [18, 42, 29, 784, 3, 0, 1023];
    assert!(Query::new(&public, &changed)
        .unwrap()
        .verify(&vk, &proof)
        .is_err());

    // Keep the field identity true while changing both claimed openings.
    // Only verification of the Akita opening can detect the modification.
    proof.quotient += F::one();
    proof.remainder -= F::from_u64(SCALE as u64);
    assert!(query.verify(&vk, &proof).is_err());
}
