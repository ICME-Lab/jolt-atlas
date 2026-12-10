//! Native World BitZ proofs for the CPU reference used by the CUDA prefix.

use common::{SecurityLevel, Shape};
use host::wire_proof;
use num_traits::ConstOne;
use tests::{Instance, prover_transcript, verifier_transcript};

type F = field::FqDefault;

#[test]
fn column_folds_have_no_extra_record_when_opening_pow_is_disabled() {
    let shape = Shape::for_log_bits(20).unwrap();
    let security = SecurityLevel::Bits128;
    let instance = Instance::<F>::with_security(shape, 51, security);
    let mut transcript = prover_transcript();
    let sent = instance
        .prover
        .send_fold(
            &instance.claim,
            &instance.table(),
            &mut transcript,
            security,
        )
        .unwrap();
    let proof = transcript.finish();

    let nonce_bytes = if security.grinding_bits(shape.log_columns()) == 0 {
        0
    } else {
        size_of::<u64>()
    };
    assert_eq!(proof.narg_string.len(), nonce_bytes);
    assert_eq!(proof.hints.len(), shape.columns() * size_of::<u128>());

    let mut transcript = verifier_transcript(&proof);
    let received = instance
        .verifier
        .receive_fold(&instance.claim, &mut transcript, security)
        .unwrap();
    assert_eq!(sent.zeta, received.zeta);
    transcript.check_eof().unwrap();
}

#[test]
fn dense_reference_proofs_round_trip_under_both_world_profiles() {
    let shape = Shape::for_log_bits(20).unwrap();
    for security in [SecurityLevel::Bits100, SecurityLevel::Bits128] {
        let mut instance = Instance::<F>::with_security(shape, 52, security);
        let mut transcript = instance.transcript.take().unwrap();
        instance
            .prover
            .prove(
                &instance.claim,
                &instance.pcs,
                &instance.data,
                instance.packed.clone(),
                &mut transcript,
            )
            .unwrap();

        let encoded = wire_proof::encode(&transcript.finish());
        let proof = wire_proof::decode(&encoded).unwrap();
        instance
            .verify(
                &instance.claim,
                &instance.pcs,
                instance.com,
                verifier_transcript(&proof),
            )
            .unwrap();
        let wrong_claim = instance.with_target(instance.claim.target() + F::ONE);
        assert!(
            instance
                .verify(
                    &wrong_claim,
                    &instance.pcs,
                    instance.com,
                    verifier_transcript(&proof)
                )
                .is_err()
        );
    }
}
