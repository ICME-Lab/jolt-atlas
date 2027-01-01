use super::*;
use atlas_algebra::{
    field::Ring,
    poly::{
        eq::EqPolynomial, multilinear::MultilinearPolynomial, multilinear::PolynomialEvaluation,
    },
};

#[test]
fn signed2_roundtrips_at_atlas_big_endian_point_and_rejects_forgery() {
    let artifacts = schedule_artifacts().unwrap();
    let num_vars = *artifacts.supported_arities().iter().next().unwrap();
    let n = 1usize << num_vars;
    let coeffs: Vec<i8> = (0..n).map(|i| ((i * 7 + 3) % 4) as i8 - 2).collect();
    let atlas_poly = MultilinearPolynomial::from(
        coeffs
            .iter()
            .map(|&v| AkitaField::from_i64(i64::from(v)))
            .collect::<Vec<_>>(),
    );
    let point: Vec<AkitaField> = (0..num_vars)
        .map(|i| AkitaField::from_u64(5 * i as u64 + 11))
        .collect();
    let expected = atlas_poly.evaluate(&point);
    // Double-check against explicit EqPolynomial inner product.
    let eq: Vec<AkitaField> = EqPolynomial::evals(&point);
    let direct: AkitaField = coeffs
        .iter()
        .zip(&eq)
        .map(|(&v, &e)| e * AkitaField::from_i64(i64::from(v)))
        .sum();
    assert_eq!(expected, direct);

    let digest = [0x42; 32];
    let params = AkitaSetupParams::signed2(num_vars, digest, artifacts);
    let (pk, vk_from_pk) = AkitaScheme::setup(params.clone()).unwrap();
    let vk_standalone = AkitaScheme::verifier_setup_from_params(&params).unwrap();

    let group = Group::from_signed_i8(coeffs).unwrap();
    let layout = group.layout();
    let (commitment, hint) = group.commit(&pk).unwrap();

    // Wire roundtrip for commitment.
    let encoded_c = commitment.encode().unwrap();
    let (decoded_c, used) = AkitaCommitment::decode_framed(&encoded_c).unwrap();
    assert_eq!(used, encoded_c.len());
    assert_eq!(decoded_c.encode().unwrap(), encoded_c);

    let seed = [0x77; 32];
    let tag = b"atlas-signed2-test";
    let proof =
        prove_opening(&pk, layout, &commitment, hint, &point, expected, tag, &seed).unwrap();

    // Wire roundtrip for proof.
    let encoded_p = proof.encode().unwrap();
    let decoded_p = AkitaBatchProof::decode_exact(&encoded_p).unwrap();
    assert_eq!(decoded_p, proof);

    // Both verifier setups (prover-derived and standalone verifier-only) must accept.
    verify_opening(
        &vk_from_pk,
        layout,
        &decoded_c,
        &point,
        expected,
        &decoded_p,
        tag,
        &seed,
    )
    .unwrap();
    verify_opening(
        &vk_standalone,
        layout,
        &decoded_c,
        &point,
        expected,
        &decoded_p,
        tag,
        &seed,
    )
    .unwrap();

    // Wrong evaluation must be rejected.
    let wrong = expected + AkitaField::from_u64(1);
    assert!(verify_opening(
        &vk_standalone,
        layout,
        &decoded_c,
        &point,
        wrong,
        &decoded_p,
        tag,
        &seed,
    )
    .is_err());

    // Wrong seed must be rejected.
    let wrong_seed = [0x78; 32];
    assert!(verify_opening(
        &vk_standalone,
        layout,
        &decoded_c,
        &point,
        expected,
        &decoded_p,
        tag,
        &wrong_seed,
    )
    .is_err());
}

#[test]
fn signed2_rejects_out_of_range_coefficients() {
    let artifacts = schedule_artifacts().unwrap();
    let num_vars = *artifacts.supported_arities().iter().next().unwrap();
    let n = 1usize << num_vars;
    let mut coeffs = vec![0i8; n];
    coeffs[0] = 2; // Outside [-2, 1]
    let params = AkitaSetupParams::signed2(num_vars, [1; 32], artifacts);
    let (pk, _) = AkitaScheme::setup(params).unwrap();
    let group = Group::from_signed_i8(coeffs).unwrap();
    assert!(group.commit(&pk).is_err());
}

#[test]
fn signed2_arc_prefix_matches_full_padded_commitment_and_opening() {
    let artifacts = schedule_artifacts().unwrap();
    let num_vars = *artifacts.supported_arities().iter().next().unwrap();
    let n = 1usize << num_vars;
    let live_len = (n * 5) / 8;
    let mut full = vec![0i8; n];
    for (i, c) in full[..live_len].iter_mut().enumerate() {
        *c = ((i * 5 + 1) % 4) as i8 - 2;
    }
    let prefix = Arc::new(full[..live_len].to_vec());
    let point: Vec<AkitaField> = (0..num_vars)
        .map(|i| AkitaField::from_u64(9 * i as u64 + 7))
        .collect();
    let eq: Vec<AkitaField> = EqPolynomial::evals(&point);
    let expected: AkitaField = full
        .iter()
        .zip(&eq)
        .map(|(&v, &e)| e * AkitaField::from_i64(i64::from(v)))
        .sum();

    let params = AkitaSetupParams::signed2(num_vars, [0x99; 32], artifacts);
    let (pk, vk) = AkitaScheme::setup(params).unwrap();

    let (c_full, _) = Group::from_signed_i8(full).unwrap().commit(&pk).unwrap();
    let arc_group = Group::from_signed_arc(prefix, live_len, num_vars, (-2, 1)).unwrap();
    let layout = arc_group.layout();
    let (c_arc, hint_arc) = arc_group.commit(&pk).unwrap();
    assert_eq!(c_arc.encode().unwrap(), c_full.encode().unwrap());

    let seed = [0x33; 32];
    let tag = b"atlas-signed2-arc-test";
    let proof = prove_opening(&pk, layout, &c_arc, hint_arc, &point, expected, tag, &seed).unwrap();
    verify_opening(&vk, layout, &c_arc, &point, expected, &proof, tag, &seed).unwrap();
}
