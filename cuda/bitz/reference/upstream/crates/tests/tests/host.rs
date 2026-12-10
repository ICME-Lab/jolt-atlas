//! The boundary, end to end: prove, serialize, deserialize, verify.
//!
//! The point of these tests is that the verifier reaches acceptance with the
//! proof arriving as nothing but bytes. The claim is not among them: both
//! sides hold it already, and in full BitZ it is derived from the PIOP rather
//! than shipped, so there is no encoding of it to round-trip.

use host::wire_proof;
use tests::{Instance, narrow_shape, verifier_transcript, wide_shape};

type F = field::FqDefault;

/// Runs an honest prover and hands back what a caller would ship.
fn shipped(instance: &mut Instance<F>) -> Vec<u8> {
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
        .expect("honest instance");

    wire_proof::encode(&transcript.finish())
}

#[test]
fn a_proof_survives_the_round_trip_through_bytes() {
    for shape in [narrow_shape(), wide_shape()] {
        let mut instance = Instance::<F>::honest(shape, 41);
        let proof_bytes = shipped(&mut instance);

        let proof = wire_proof::decode(&proof_bytes).expect("its own encoding");

        // narg string: GKR messages and the opening's records
        // hint stream: column folds and the opening proof
        let wire_proof = wire_proof::WireProof::new(&proof);
        assert!(wire_proof.hints.len() > 16 * shape.columns());
        assert_eq!(wire_proof.byte_len(), proof_bytes.len());

        // Verification against the decoded proof, with the claim supplied
        // the way a caller supplies it on both sides.
        instance
            .verify(
                &instance.claim,
                &instance.pcs,
                instance.com,
                verifier_transcript(&proof),
            )
            .expect("honest proof");
    }
}

#[test]
fn a_tampered_fold_is_left_for_the_verifier_to_catch() {
    // The container frames but does not authenticate: a tampered fold decodes
    // cleanly and the sponge refuses it on replay.
    let shape = wide_shape();
    let mut instance = Instance::<F>::honest(shape, 43);
    let proof_bytes = shipped(&mut instance);

    let mut tampered = proof_bytes.clone();
    let last_fold_byte = 32 + 16 * shape.columns() - 1;
    tampered[last_fold_byte] ^= 0x80;

    let proof = wire_proof::decode(&tampered).expect("a payload is opaque to the frame");
    assert_ne!(proof, wire_proof::decode(&proof_bytes).unwrap());

    let transcript = verifier_transcript(&proof);
    assert!(
        instance
            .verify(&instance.claim, &instance.pcs, instance.com, transcript)
            .is_err(),
        "a tampered fold must not verify"
    );
}
