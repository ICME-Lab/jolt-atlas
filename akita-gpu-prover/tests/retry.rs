use super::Metal;

#[test]
fn replay_multibyte_fold_nonce() {
    let gpu = Metal::new().unwrap();
    let key = gpu.prepare_akita_root(13, 2, [7; 32]).unwrap();
    let committed = key.commit_resident(&[16; 1024]).unwrap();
    let point = [3u128; 13];
    let opening = committed
        .open_at(&gpu.upload(&point).unwrap(), b"retry", 130, &|_| Ok(()))
        .unwrap();
    assert_eq!(opening.fold_nonce, 130);
    let mut proof = opening.root_prefix();
    let reduce = |bytes: &[u8]| {
        crate::reduce_root_range(
            [7; 32],
            b"retry",
            &committed.payload(),
            &point,
            &opening.values,
            bytes,
        )
    };
    reduce(&proof).unwrap();
    let mut at = 256;
    while proof[at] >= 128 {
        at += 1;
    }
    at += 1;
    assert_eq!(&proof[at..at + 2], &[130, 1]);
    proof[at + 1] = 32;
    assert_eq!(
        reduce(&proof).unwrap_err(),
        "fold response nonce out of range"
    );
}

#[test]
fn terminal_opening_matches_native_challenges_and_checks_public_evaluation() {
    use akita_challenges::{
        FoldChallengeDrawDomain, FoldChallengeFamily, OperatorNormRejection, SparseChallengeConfig,
    };
    use akita_config::proof_optimized::fp128::Field;
    use akita_types::{derive_public_matrix_prefix, AkitaSetupSeed};
    let gpu = Metal::new().unwrap();
    let seed = [73; 32];
    let key = gpu.prepare_akita_root(16, 47, seed).unwrap();
    let point: Vec<_> = (3u128..20).collect();
    let eq = crate::equality(&point.iter().rev().copied().collect::<Vec<_>>());
    let witness: Vec<i8> = (0..93696usize)
        .map(|i| ((i * 191 + i / 7) % 64) as i8 - 32)
        .collect();
    let value = witness.iter().zip(eq).fold(0, |a, (&v, e)| {
        let x = crate::mul(e, v.unsigned_abs() as u128);
        if v < 0 {
            crate::sub(a, x)
        } else {
            crate::add(a, x)
        }
    });
    // A saved duplex boundary as it would be passed by the previous reduction.
    let state = [71u64; 25];
    let mut words = state.to_vec();
    words.push(3 | (17u64 << 32));
    let prior = gpu.upload(&words).unwrap();
    let wall = std::time::Instant::now();
    let (commitment, proof, seconds) = key
        .terminal(
            &gpu.upload(&witness).unwrap(),
            &gpu.upload(&point).unwrap(),
            &gpu.upload(&[value]).unwrap(),
            &prior,
        )
        .unwrap();
    eprintln!(
        "Akita terminal prover {:.3} ms wall, {:.3} ms GPU, {} proof bytes",
        wall.elapsed().as_secs_f64() * 1000.,
        seconds * 1000.,
        proof.len()
    );
    let key = derive_public_matrix_prefix::<Field>(65536, &AkitaSetupSeed::shake256_paged_v1(seed));
    let key: Vec<_> = key
        .as_field_slice()
        .iter()
        .map(|x| x.to_canonical_u128())
        .collect();
    let reader = |bytes| crate::Reader {
        wire: bytes,
        sponge: state,
        input: 3,
        output: 17,
    };
    let mut ch = reader(&proof);
    for v in point.iter().chain([&value]) {
        ch.absorb(&v.to_le_bytes())
    }
    ch.fields::<320>().unwrap();
    let (dig, tail) = ch.wire.split_at(32);
    ch.wire = tail;
    ch.absorb(dig);
    ch.nonce().unwrap();
    ch.work(3).unwrap();
    let family = FoldChallengeFamily::new(
        FoldChallengeDrawDomain::EvaluationTrace,
        64,
        SparseChallengeConfig {
            count_pm1: 31,
            count_pm2: 11,
        },
        Some(OperatorNormRejection::D64_SELECTIVE_L2),
    )
    .unwrap();
    for (count, pool) in [(6usize, 327usize), (16, 478)] {
        let stream = family.stream(count).unwrap();
        assert_eq!(stream.candidates(), pool);
        let mut reference = crate::Reader { wire: &[], ..ch };
        let mut local = crate::Reader { wire: &[], ..ch };
        let message: Vec<_> = (0..stream.message_len() / 8)
            .flat_map(|_| reference.draw().to_le_bytes())
            .collect();
        let native = stream.decode(&message).unwrap().unwrap();
        let actual = crate::filtered_coins(&mut local, count, pool).unwrap();
        for (a, n) in actual.iter().zip(native) {
            let mut c = [0i8; 64];
            for (&j, &v) in n.positions.iter().zip(n.coeffs.iter()) {
                c[j as usize] = v;
            }
            assert_eq!(a, &c);
        }
    }
    let wall = std::time::Instant::now();
    crate::verify_terminal(reader(&proof), &commitment, &point, value, &key).unwrap();
    eprintln!(
        "Akita terminal independent verifier {:.3} ms",
        wall.elapsed().as_secs_f64() * 1000.
    );
    let mut bad = proof.clone();
    let last = bad.len() - 2;
    bad[last] ^= 4;
    assert!(crate::verify_terminal(reader(&bad), &commitment, &point, value, &key).is_err());
    let mut different = commitment.clone();
    *different.last_mut().unwrap() ^= 1;
    assert!(crate::verify_terminal(reader(&proof), &different, &point, value, &key).is_err());
    assert!(crate::verify_terminal(
        reader(&proof),
        &commitment,
        &point,
        crate::add(value, 1),
        &key
    )
    .is_err());
}
