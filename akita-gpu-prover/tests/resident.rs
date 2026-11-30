#![cfg(target_os = "macos")]
use akita_gpu_prover::{Error, Gpu, Tensor, F};
fn fields(raw: &[u32]) -> Vec<F> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|w| {
            F::from_u128(
                w[0] as u128
                    | ((w[1] as u128) << 32)
                    | ((w[2] as u128) << 64)
                    | ((w[3] as u128) << 96),
            )
        })
        .collect()
}
fn remainders(raw: &[u32]) -> Vec<F> {
    raw.iter().map(|&v| F::from_u64(v as u64)).collect()
}
fn integers(raw: &[u32]) -> Vec<i32> {
    raw.iter().map(|&x| x as i32).collect()
}
#[test]
fn projection_range_and_ring_commit_share_one_submission() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let x = p.integers(&[3, -2, 5, 7, 8, -9, 2, 1]).unwrap();
    let w = p.integers(&[4, 2, -1, 3, 2, 0, 1, 2]).unwrap();
    let bias = p.integers(&[5, 3]).unwrap();
    let y = p.projection(x, w, bias, [2, 4, 2], 2).unwrap();
    let addresses = p.range_addresses(y.values, 5, false).unwrap();
    let matrix: Vec<_> = (0..128).map(|i| F::from_u64(i as u64 + 1)).collect();
    let key_data = p.fields(&matrix).unwrap();
    let key = p.ring_key(key_data, 1, 2, 64).unwrap();
    let image = p.ring_commit(&key, addresses).unwrap();
    let got = p
        .execute(&[y.values, y.remainders, addresses, image])
        .unwrap();
    assert_eq!(got.submissions, 1);
    assert_eq!(got.dispatches, 5);
    let expected = [11, 9, 8, 8];
    assert_eq!(integers(&got.outputs[0]), expected);
    assert_eq!(
        remainders(&got.outputs[1]),
        [
            F::from_u64(0),
            F::from_u64(1),
            F::from_u64(3),
            F::from_u64(0)
        ]
    );
    let addr: Vec<_> = expected
        .into_iter()
        .flat_map(|x| [(x & 15) as usize, (x >> 4) as usize])
        .collect();
    let source: Vec<_> = (0..128)
        .map(|i| F::from_u64(u64::from(addr[i / 16] == i % 16)))
        .collect();
    assert_eq!(
        fields(&got.outputs[3]),
        convolution(&matrix, &source, 1, 2, 64)
    );
}
fn convolution(matrix: &[F], source: &[F], rows: usize, columns: usize, n: usize) -> Vec<F> {
    let batches = source.len() / (columns * n);
    let mut result = vec![F::zero(); batches * rows * n];
    for batch in 0..batches {
        for r in 0..rows {
            for col in 0..columns {
                for i in 0..n {
                    for j in 0..n {
                        let v = matrix[(r * columns + col) * n + i]
                            * source[(batch * columns + col) * n + j];
                        let at = (batch * rows + r) * n + (i + j) % n;
                        result[at] += if i + j < n { v } else { -v };
                    }
                }
            }
        }
    }
    result
}
#[test]
fn crt_handles_full_field_keys_negative_digits_and_multiple_tiles() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let (rows, columns, n, batches) = (5, 17, 8, 2);
    let matrix: Vec<_> = (0..rows * columns * n)
        .map(|i| {
            if i % 2 == 0 {
                F::from_u128((1u128 << 127) + i as u128 * 991)
            } else {
                -F::from_u64(i as u64 + 1)
            }
        })
        .collect();
    let source: Vec<i8> = (0..batches * columns * n)
        .map(|i| (i % 251) as i16 - 125)
        .map(|i| i as i8)
        .collect();
    let m = p.fields(&matrix).unwrap();
    let k = p.ring_key(m, rows, columns, n).unwrap();
    let s = p.digits(&source).unwrap();
    let y = p.ring_commit(&k, s).unwrap();
    let got = p.execute(&[y]).unwrap();
    let expected = convolution(
        &matrix,
        &source
            .iter()
            .map(|&x| F::from_i64(x as i64))
            .collect::<Vec<_>>(),
        rows,
        columns,
        n,
    );
    assert_eq!(fields(&got.outputs[0]), expected);
    assert_eq!(got.submissions, 1);
}
#[test]
fn onehot_and_signed_digit_ring_images_match_for_large_degree() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let n = 1024;
    let addresses: Vec<_> = (0..n / 16).map(|i| (i % 17) as u8).collect();
    let expanded: Vec<_> = (0..n)
        .map(|i| i8::from(addresses[i / 16] as usize == i % 16))
        .collect();
    let matrix: Vec<_> = (0..n).map(|i| F::from_i64(i as i64 - 600)).collect();
    let m = p.fields(&matrix).unwrap();
    let k = p.ring_key(m, 1, 1, n).unwrap();
    let a = p.addresses(&addresses).unwrap();
    let b = p.digits(&expanded).unwrap();
    let x = p.ring_commit(&k, a).unwrap();
    let y = p.ring_commit(&k, b).unwrap();
    let got = p.execute(&[x, y]).unwrap();
    assert_eq!(got.outputs[0], got.outputs[1]);
    assert_eq!(
        fields(&got.outputs[0]),
        convolution(
            &matrix,
            &expanded
                .iter()
                .map(|&x| F::from_i64(x as i64))
                .collect::<Vec<_>>(),
            1,
            1,
            n
        )
    );
}
#[test]
fn integer_projection_keeps_i128_cancellation_and_floor_remainders() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let m = i32::MAX;
    let x = p.integers(&[m, m, m, m, m, m, -3, 1]).unwrap();
    let w = p.integers(&[m, m, m, -m, -m, -m, 1, 1]).unwrap();
    let b = p.integers(&[0]).unwrap();
    let y = p.projection(x, w, b, [1, 8, 1], 1).unwrap();
    let got = p.execute(&[y.values, y.remainders]).unwrap();
    assert_eq!(integers(&got.outputs[0]), [-1]);
    assert_eq!(remainders(&got.outputs[1]), [F::zero()]);
    let mut p = gpu.program().unwrap();
    let x = p.integers(&[-3]).unwrap();
    let w = p.integers(&[1]).unwrap();
    let b = p.integers(&[0]).unwrap();
    let y = p.projection(x, w, b, [1, 1, 1], 1).unwrap();
    let got = p.execute(&[y.values, y.remainders]).unwrap();
    assert_eq!(integers(&got.outputs[0]), [-2]);
    assert_eq!(remainders(&got.outputs[1]), [F::one()]);
}
#[test]
fn arithmetic_failures_reject_the_whole_program() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let x = p.integers(&[i32::MAX]).unwrap();
    let w = p.integers(&[2]).unwrap();
    let b = p.integers(&[0]).unwrap();
    let y = p.projection(x, w, b, [1, 1, 1], 0).unwrap();
    assert!(matches!(p.execute(&[y.values]), Err(Error::Arithmetic(1))));
    let mut p = gpu.program().unwrap();
    let x = p.integers(&[32]).unwrap();
    let a = p.range_addresses(x, 5, false).unwrap();
    assert!(matches!(p.execute(&[a]), Err(Error::Arithmetic(4))));
}
#[test]
fn lookup_linear_fold_and_quadratic_messages_remain_on_device() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let source: Vec<_> = (0..1024).map(|i| (i % 23) - 11).collect();
    let input = p.integers(&source).unwrap();
    let lut = p.integers(&[2, 3, 5, 7, 11]).unwrap();
    let table = p.lookup(input, lut, -2).unwrap();
    let factors = p.fields(&[F::from_u64(3), F::from_u64(5)]).unwrap();
    let y = p.linear(input, table, factors).unwrap();
    let r = F::from_u64(17);
    let challenge = p.fields(&[r]).unwrap();
    let folded = p.fold(y, challenge).unwrap();
    let q = p.quadratic_coefficients(y, table).unwrap();
    let got = p.execute(&[y, folded, q]).unwrap();
    let expected: Vec<_> = source
        .iter()
        .map(|&x| {
            let tab = [2, 3, 5, 7, 11][(x + 2).clamp(0, 4) as usize];
            F::from_i64(x as i64) * F::from_u64(3) + F::from_u64(tab) * F::from_u64(5)
        })
        .collect();
    assert_eq!(fields(&got.outputs[0]), expected);
    let bound: Vec<_> = expected
        .as_chunks::<2>()
        .0
        .iter()
        .map(|a| a[0] + r * (a[1] - a[0]))
        .collect();
    assert_eq!(fields(&got.outputs[1]), bound);
    let coeff = fields(&got.outputs[2]);
    let mut full = [F::zero(); 3];
    for group in coeff.as_chunks::<3>().0.iter() {
        for j in 0..3 {
            full[j] += group[j];
        }
    }
    let mut sum = F::zero();
    for (i, &x) in source.iter().enumerate() {
        let tab = [2, 3, 5, 7, 11][(x + 2).clamp(0, 4) as usize];
        sum += expected[i] * F::from_u64(tab);
    }
    assert_eq!(full[0] + full[0] + full[1] + full[2], sum);
    assert_eq!(got.submissions, 1);
}
#[test]
fn foreign_handles_and_bad_dimensions_are_rejected_before_recording() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let mut other = gpu.program().unwrap();
    let a = p.integers(&[1]).unwrap();
    let b = other.integers(&[2]).unwrap();
    assert!(p.add(a, b).is_err());
    let c = p.integers(&[1, 2]).unwrap();
    assert!(p.add(a, c).is_err());
    assert!(p.addresses(&[17]).is_err());
    assert!(p.range_addresses(a, 65, false).is_err());
    let _: Tensor = a;
}

#[test]
fn independent_modular_reference_checks_host_and_gpu_field_products() {
    const P: u128 = u128::MAX - 0xffffa7f7 + 1;
    fn add(a: u128, b: u128) -> u128 {
        if a >= P - b {
            a - (P - b)
        } else {
            a + b
        }
    }
    fn multiply(mut a: u128, mut b: u128) -> u128 {
        let mut result = 0;
        while b != 0 {
            if b & 1 != 0 {
                result = add(result, a);
            }
            a = add(a, a);
            b >>= 1;
        }
        result
    }
    let mut seed = 0xdeadbeef112233445566778899aabbccu128;
    let mut values = vec![0, 1, P - 1, P - 2, 1 << 127, u64::MAX as u128];
    for _ in 0..500 {
        seed ^= seed << 23;
        seed ^= seed >> 19;
        seed ^= seed << 7;
        values.push(seed % P);
    }
    for pair in values.windows(2) {
        assert_eq!(
            (F::from_u128(pair[0]) * F::from_u128(pair[1])).to_canonical_u128(),
            multiply(pair[0], pair[1])
        );
    }
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let x = p
        .fields(&values.iter().map(|&v| F::from_u128(v)).collect::<Vec<_>>())
        .unwrap();
    let zero = p.fields(&vec![F::zero(); values.len()]).unwrap();
    let coefficient = P - 12345;
    let coefficients = p.fields(&[F::from_u128(coefficient), F::zero()]).unwrap();
    let y = p.linear(x, zero, coefficients).unwrap();
    let got = p.execute(&[y]).unwrap();
    for (&expected, w) in values.iter().zip(got.outputs[0].as_chunks::<4>().0.iter()) {
        let actual =
            w[0] as u128 | ((w[1] as u128) << 32) | ((w[2] as u128) << 64) | ((w[3] as u128) << 96);
        assert!(actual < P);
        assert_eq!(actual, multiply(expected, coefficient));
    }
}

type NativeField = akita_config::proof_optimized::fp128::Field;
fn native_values(x: &[F]) -> Vec<NativeField> {
    x.iter()
        .map(|x| {
            // F already stores a canonical representative of the same prime.
            unsafe { NativeField::from_canonical_u128(x.to_canonical_u128()) }
        })
        .collect()
}
#[test]
fn resident_transcript_matches_native_akita_messages_pow_and_challenge_groups() {
    use akita_params::{ChallengeFieldOrder, GrindingPlan, GrindingRun, GrindingSite};
    use akita_transcript::{
        bind_instance, ext_challenges, new_prover_channel, send_field_group, ProtocolSiteId,
    };
    use akita_types::{GrindingReplay, ProverGrinding};
    let gpu = Gpu::new().unwrap();
    for (loss, count) in [(0, 1), (1, 3), (2, 1), (3, 16), (256, 4)] {
        let session = b"resident-independent-transcript";
        let descriptor = b"public-descriptor-for-reference";
        let values: Vec<_> = (0..19)
            .map(|i| F::from_u128((1u128 << 126) + i * 777))
            .collect();
        let mut p = gpu.program().unwrap();
        let mut transcript = p.transcript(session, descriptor).unwrap();
        let input = p.fields(&values).unwrap();
        let sent = p.send_fields(&mut transcript, input).unwrap();
        let (challenge, nonce) = p.challenges(&mut transcript, count, loss).unwrap();
        let (next, _) = p.challenges(&mut transcript, 2, 0).unwrap();
        let got = p
            .execute(&[sent.storage, nonce.storage, challenge, next])
            .unwrap();
        let mut state = new_prover_channel(session);
        bind_instance(&mut state, descriptor).unwrap();
        send_field_group(
            &mut state,
            ProtocolSiteId::default(),
            &native_values(&values),
        )
        .unwrap();
        let expected = if loss == 0 {
            ext_challenges::<NativeField, _>(&mut state, ProtocolSiteId::default(), count).unwrap()
        } else {
            let order =
                ChallengeFieldOrder::from_field(128, 1, u128::MAX - 0xffffa7f7 + 1).unwrap();
            let site = GrindingSite::EvaluationBatch { level: 0 };
            let plan = GrindingPlan::new(
                vec![GrindingRun::proof_of_work(site, loss, order).unwrap()],
                order,
            )
            .unwrap();
            let mut grinding = ProverGrinding::new(&mut state, &plan);
            let r = grinding
                .grinded_ext_challenges::<NativeField>(site, count)
                .unwrap();
            grinding.finish().unwrap();
            r
        };
        let expected_next =
            ext_challenges::<NativeField, _>(&mut state, ProtocolSiteId::default(), 2).unwrap();
        assert_eq!(
            fields(&got.outputs[2])
                .iter()
                .map(|v| v.to_canonical_u128())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|v| v.to_canonical_u128())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            fields(&got.outputs[3])
                .iter()
                .map(|v| v.to_canonical_u128())
                .collect::<Vec<_>>(),
            expected_next
                .iter()
                .map(|v| v.to_canonical_u128())
                .collect::<Vec<_>>()
        );
        let mut proof = sent.bytes(&got.outputs[0]).unwrap();
        proof.extend(nonce.bytes(&got.outputs[1]).unwrap());
        assert_eq!(proof, state.narg_string());
        assert_eq!(got.submissions, 1);
    }
}
#[test]
fn dependent_sumchecks_keep_claims_and_transcript_on_gpu_and_reject_false_claim() {
    use akita_params::{
        ChallengeFieldOrder, GrindingPlan, GrindingRun, GrindingSite, SumcheckProtocol,
    };
    use akita_transcript::{
        bind_instance, new_prover_channel, public_fields, send_field_group, ProtocolSiteId,
    };
    use akita_types::{GrindingReplay, ProverGrinding};
    let gpu = Gpu::new().unwrap();
    let n = 1024;
    let x: Vec<_> = (0..n).map(|i| F::from_i64(i as i64 % 31 - 15)).collect();
    let y: Vec<_> = (0..n).map(|i| F::from_i64(i as i64 % 11 - 5)).collect();
    let claim = x.iter().zip(&y).fold(F::zero(), |s, (&a, &b)| s + a * b);
    let session = b"sumcheck-native-independent";
    let descriptor = b"dot-products-without-host-rounds";
    for false_claim in [false, true] {
        let mut p = gpu.program().unwrap();
        let mut transcript = p.transcript(session, descriptor).unwrap();
        let a = p.fields(&x).unwrap();
        let b = p.fields(&y).unwrap();
        let input = p
            .fields(&[claim + F::from_u64(false_claim as u64)])
            .unwrap();
        let reduction = p
            .quadratic_sumcheck(&mut transcript, a, b, input, 2)
            .unwrap();
        let outputs: Vec<_> = reduction
            .messages
            .iter()
            .map(|w| w.storage)
            .chain([
                reduction.point,
                reduction.claim,
                reduction.left,
                reduction.right,
            ])
            .collect();
        let result = p.execute(&outputs);
        if false_claim {
            assert!(matches!(result, Err(Error::Arithmetic(32))));
            continue;
        }
        let got = result.unwrap();
        let site = |round| GrindingSite::SumcheckRound {
            protocol: SumcheckProtocol::Stage2,
            level: 0,
            stage: 0,
            round,
        };
        let order = ChallengeFieldOrder::from_field(128, 1, u128::MAX - 0xffffa7f7 + 1).unwrap();
        let plan = GrindingPlan::new(
            (0..10)
                .map(|r| GrindingRun::proof_of_work(site(r), 2, order).unwrap())
                .collect(),
            order,
        )
        .unwrap();
        let mut state = new_prover_channel(session);
        bind_instance(&mut state, descriptor).unwrap();
        public_fields(
            &mut state,
            ProtocolSiteId::default(),
            &native_values(&[claim]),
        )
        .unwrap();
        let mut grinding = ProverGrinding::new(&mut state, &plan);
        let mut left = x.clone();
        let mut right = y.clone();
        let mut expected_claim = claim;
        let mut points = Vec::new();
        let mut bytes = Vec::new();
        for round in 0..10 {
            let mut q0 = F::zero();
            let mut q2 = F::zero();
            for (a, b) in left.as_chunks::<2>().0.iter().zip(right.as_chunks::<2>().0) {
                q0 += a[0] * b[0];
                q2 += (a[1] - a[0]) * (b[1] - b[0]);
            }
            send_field_group(
                grinding.state_mut(),
                ProtocolSiteId::default(),
                &native_values(&[q0, q2]),
            )
            .unwrap();
            let r = F::from_u128(
                grinding
                    .grinded_ext_challenge::<NativeField>(site(round))
                    .unwrap()
                    .to_canonical_u128(),
            );
            let q1 = expected_claim - q0 - q0 - q2;
            expected_claim = q0 + r * (q1 + r * q2);
            points.push(r);
            left = left
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| v[0] + r * (v[1] - v[0]))
                .collect();
            right = right
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| v[0] + r * (v[1] - v[0]))
                .collect();
            bytes.extend(
                reduction.messages[round as usize]
                    .bytes(&got.outputs[round as usize])
                    .unwrap(),
            );
        }
        grinding.finish().unwrap();
        assert_eq!(bytes, state.narg_string());
        assert_eq!(fields(&got.outputs[10]), points);
        assert_eq!(fields(&got.outputs[11]), [expected_claim]);
        assert_eq!(fields(&got.outputs[12]), left);
        assert_eq!(fields(&got.outputs[13]), right);
        assert_eq!(got.submissions, 1);
    }
}

#[test]
fn gpu_public_setup_matches_native_shake_pages_and_prefix_reuse() {
    let gpu = Gpu::new().unwrap();
    let seed = [19u8; 32];
    let mut p = gpu.program().unwrap();
    let short = p.public_setup(seed, 17).unwrap();
    let full = p.public_setup(seed, 4101).unwrap();
    let got = p.execute(&[short, full]).unwrap();
    let native = akita_types::derive_public_matrix_prefix::<NativeField>(
        4101,
        &akita_types::AkitaSetupSeed::shake256_paged_v1(seed),
    );
    let expected: Vec<_> = native
        .as_field_slice()
        .iter()
        .map(|x| x.to_canonical_u128())
        .collect();
    let actual: Vec<_> = fields(&got.outputs[1])
        .iter()
        .map(|x| x.to_canonical_u128())
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(fields(&got.outputs[0]), fields(&got.outputs[1])[..17]);
    assert_eq!(got.submissions, 1);
}
#[test]
fn balanced_ring_digits_feed_successor_commitment_without_readback() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let n = 64;
    let depth = 43;
    let matrix: Vec<_> = (0..n)
        .map(|i| F::from_u128((1u128 << 126) + i as u128))
        .collect();
    let source: Vec<_> = (0..n).map(|i| (i % 15) as i8 - 7).collect();
    let ma = p.fields(&matrix).unwrap();
    let sa = p.digits(&source).unwrap();
    let a = p.ring_key(ma, 1, 1, n).unwrap();
    let image = p.ring_commit(&a, sa).unwrap();
    let digits = p.balanced_digits(image, 3, depth, n).unwrap();
    let mb = p.public_setup([31; 32], depth * n).unwrap();
    let b = p.ring_key(mb, 1, depth, n).unwrap();
    let successor = p.ring_commit(&b, digits).unwrap();
    let got = p.execute(&[image, digits, successor, mb]).unwrap();
    let raw: Vec<_> = got.outputs[1]
        .iter()
        .flat_map(|v| v.to_le_bytes().map(|b| b as i8))
        .collect();
    let original = fields(&got.outputs[0]);
    for i in 0..n {
        let mut sum = F::zero();
        let mut scale = F::one();
        for d in 0..depth {
            let digit = raw[d * n + i];
            assert!((-4..4).contains(&digit));
            sum += scale * F::from_i64(digit as i64);
            scale = scale * F::from_u64(8);
        }
        assert_eq!(sum, original[i]);
    }
    assert_eq!(
        fields(&got.outputs[2]),
        convolution(
            &fields(&got.outputs[3]),
            &raw.iter()
                .map(|&x| F::from_i64(x as i64))
                .collect::<Vec<_>>(),
            1,
            depth,
            n
        )
    );
    assert_eq!(got.submissions, 1);
    let mut p = gpu.program().unwrap();
    let input = p.fields(&[F::from_u64(100); 4]).unwrap();
    let output = p.balanced_digits(input, 2, 1, 4).unwrap();
    assert!(matches!(p.execute(&[output]), Err(Error::Arithmetic(64))));
}

#[test]
fn rms_and_layer_normalization_keep_full_integer_precision() {
    use akita_gpu_prover::Normalization;
    let gpu = Gpu::new().unwrap();
    for (input, width, fraction, epsilon) in [
        (vec![3, -7, 11, 9, 8, -2, 7, 13], 4, 4, 3u64),
        (
            vec![i32::MIN, i32::MAX, i32::MIN, i32::MAX],
            4,
            14,
            u64::MAX,
        ),
    ] {
        for centered in [false, true] {
            let gain = vec![1i32 << fraction; width];
            let bias = vec![1; width];
            let mut p = gpu.program().unwrap();
            let x = p.integers(&input).unwrap();
            let g = p.integers(&gain).unwrap();
            let b = p.integers(&bias).unwrap();
            let parameters = Normalization {
                gain: g,
                bias: b,
                epsilon,
                centered,
            };
            let norm = p
                .normalize(x, input.len() / width, width, fraction, &parameters)
                .unwrap();
            let got = p
                .execute(&[
                    norm.values,
                    norm.quotient,
                    norm.division_remainder,
                    norm.product_remainder,
                ])
                .unwrap();
            let mut outputs = Vec::new();
            let mut quotients = Vec::new();
            let mut division = Vec::new();
            let mut product = Vec::new();
            for row in input.chunks_exact(width) {
                let sum: i128 = if centered {
                    row.iter().map(|&x| x as i128).sum()
                } else {
                    0
                };
                let mean = sum.div_euclid(width as i128);
                let squares: i128 = row.iter().map(|&x| (x as i128 - mean).pow(2)).sum();
                let var = squares / width as i128 + epsilon as i128;
                let root = (var as u128).isqrt() as i128;
                for (i, &x) in row.iter().enumerate() {
                    let numerator = (x as i128 - mean) << fraction;
                    let q = numerator.div_euclid(root);
                    let raw = q * gain[i] as i128;
                    outputs.push(i32::try_from((raw >> fraction) + bias[i] as i128).unwrap());
                    quotients.push(q as i64);
                    division.push((numerator - q * root) as u64);
                    product.push(F::from_u128(raw.rem_euclid(1i128 << fraction) as u128));
                }
            }
            assert_eq!(integers(&got.outputs[0]), outputs);
            assert_eq!(
                got.outputs[1]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|w| (w[0] as u64 | ((w[1] as u64) << 32)) as i64)
                    .collect::<Vec<_>>(),
                quotients
            );
            assert_eq!(
                got.outputs[2]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|w| w[0] as u64 | ((w[1] as u64) << 32))
                    .collect::<Vec<_>>(),
                division
            );
            assert_eq!(remainders(&got.outputs[3]), product);
            assert_eq!(got.submissions, 1);
        }
    }
}
#[test]
fn gated_and_plain_mlp_forward_match_independent_integer_reference() {
    use akita_gpu_prover::{Activation, Affine, Mlp};
    let gpu = Gpu::new().unwrap();
    let (rows, width, hidden, fraction) = (3, 4, 8, 3);
    let input: Vec<i32> = (0..rows * width).map(|i| i as i32 - 5).collect();
    let make = |o: usize, n: usize, seed: usize| -> Vec<i32> {
        (0..o * n).map(|i| ((i * seed) % 19) as i32 - 9).collect()
    };
    let up = make(hidden, width, 3);
    let gate = make(hidden, width, 5);
    let down = make(width, hidden, 7);
    let corrections: Vec<_> = (0..16).map(|i| -((i - 8i32).abs() % 3)).collect();
    let project = |values: &[i32], weights: &[i32], n: usize, o: usize| -> Vec<i32> {
        values
            .chunks_exact(n)
            .flat_map(|row| {
                (0..o).map(move |j| {
                    let raw: i128 = row
                        .iter()
                        .zip(&weights[j * n..(j + 1) * n])
                        .map(|(&a, &b)| a as i128 * b as i128)
                        .sum();
                    (raw >> fraction) as i32
                })
            })
            .collect()
    };
    for gated in [false, true] {
        let mut p = gpu.program().unwrap();
        let x = p.integers(&input).unwrap();
        let up_weight = p.integers(&up).unwrap();
        let up_bias = p.integers(&vec![0; hidden]).unwrap();
        let gate_weight = p.integers(&gate).unwrap();
        let gate_bias = p.integers(&vec![0; hidden]).unwrap();
        let down_weight = p.integers(&down).unwrap();
        let down_bias = p.integers(&vec![0; width]).unwrap();
        let lut = p.integers(&corrections).unwrap();
        let model = Mlp {
            up: Affine {
                weights: up_weight,
                bias: up_bias,
                input: width,
                output: hidden,
            },
            gate: gated.then_some(Affine {
                weights: gate_weight,
                bias: gate_bias,
                input: width,
                output: hidden,
            }),
            down: Affine {
                weights: down_weight,
                bias: down_bias,
                input: hidden,
                output: width,
            },
            activation: Activation {
                correction: lut,
                lower: -8,
            },
        };
        let trace = p.mlp(x, rows, fraction, &model).unwrap();
        let got = p.execute(&[trace.down.values]).unwrap();
        let u = project(&input, &up, width, hidden);
        let g = if gated {
            project(&input, &gate, width, hidden)
        } else {
            u.clone()
        };
        let activated: Vec<_> = g
            .iter()
            .map(|&x| x.max(0) + corrections[(x + 8).clamp(0, 15) as usize])
            .collect();
        let combined: Vec<_> = activated
            .iter()
            .zip(&u)
            .map(|(&a, &u)| {
                if gated {
                    ((a as i128 * u as i128) >> fraction) as i32
                } else {
                    a
                }
            })
            .collect();
        assert_eq!(
            integers(&got.outputs[0]),
            project(&combined, &down, hidden, width)
        );
        assert_eq!(got.submissions, 1);
    }
}

#[test]
#[ignore = "explicit local Metal component timing, not a full model proof"]
fn measure_resident_rewrite() {
    use std::time::Instant;
    let gpu = Gpu::new().unwrap();
    let n = 1usize << 20;
    let digits: Vec<_> = (0..n).map(|i| (i % 17) as i8 - 8).collect();
    let square_sum: u64 = (0..17)
        .map(|i| {
            let x = i as i64 - 8;
            (x * x) as u64 * (n / 17 + usize::from(i < n % 17)) as u64
        })
        .sum();
    let mut csv =
        String::from("case,elements,trial,record_ms,execute_ms,gpu_ms,dispatches,submissions\n");
    for trial in 0..6 {
        let start = Instant::now();
        let mut p = gpu.program().unwrap();
        let mut transcript = p
            .transcript(b"resident-rewrite-benchmark", b"degree=2;loss=2")
            .unwrap();
        let x = p.digits(&digits).unwrap();
        let claim = p.fields(&[F::from_u64(square_sum)]).unwrap();
        let reduction = p
            .quadratic_sumcheck(&mut transcript, x, x, claim, 2)
            .unwrap();
        let record = start.elapsed();
        let output = p.execute(&[reduction.claim]).unwrap();
        if trial > 0 {
            csv.push_str(&format!(
                "native_quadratic,{n},{trial},{:.6},{:.6},{:.6},{},{}\n",
                record.as_secs_f64() * 1000.,
                output.wall_time.as_secs_f64() * 1000.,
                output.gpu_time.as_secs_f64() * 1000.,
                output.dispatches,
                output.submissions
            ));
        }
    }
    for trial in 0..6 {
        let start = Instant::now();
        let mut p = gpu.program().unwrap();
        let setup = p.public_setup([37; 32], 4 * 32 * 256).unwrap();
        let key = p.ring_key(setup, 4, 32, 256).unwrap();
        let source = p
            .addresses(&(0..n / 16).map(|i| (i % 16) as u8).collect::<Vec<_>>())
            .unwrap();
        let image = p.ring_commit(&key, source).unwrap();
        let balanced = p.balanced_digits(image, 3, 43, 256).unwrap();
        let record = start.elapsed();
        let output = p.execute(&[image]).unwrap();
        let _ = balanced;
        if trial > 0 {
            csv.push_str(&format!(
                "setup_inner_commit_digits,{n},{trial},{:.6},{:.6},{:.6},{},{}\n",
                record.as_secs_f64() * 1000.,
                output.wall_time.as_secs_f64() * 1000.,
                output.gpu_time.as_secs_f64() * 1000.,
                output.dispatches,
                output.submissions
            ));
        }
    }
    {
        let mut p = gpu.program().unwrap();
        let setup = p.public_setup([37; 32], 4 * 32 * 256).unwrap();
        let key = p.ring_key(setup, 4, 32, 256).unwrap();
        let source = p
            .addresses(&(0..n / 16).map(|i| (i % 16) as u8).collect::<Vec<_>>())
            .unwrap();
        p.flush(&[]).unwrap();
        for trial in 0..6 {
            let start = Instant::now();
            let image = p.ring_commit(&key, source).unwrap();
            let balanced = p.balanced_digits(image, 3, 43, 256).unwrap();
            p.retire(image).unwrap();
            p.retire(balanced).unwrap();
            let record = start.elapsed();
            let output = p.flush(&[]).unwrap();
            if trial > 0 {
                csv.push_str(&format!(
                    "cached_inner_commit_digits,{n},{trial},{:.6},{:.6},{:.6},{},{}\n",
                    record.as_secs_f64() * 1000.,
                    output.wall_time.as_secs_f64() * 1000.,
                    output.gpu_time.as_secs_f64() * 1000.,
                    output.dispatches,
                    output.submissions
                ));
            }
        }
    }
    // Qwen3-sized MLP arithmetic, synthetic values. No model-proof claim.
    for rows in [64usize, 256] {
        use akita_gpu_prover::{Activation, Affine, Mlp, Normalization};
        let width = 1024;
        let hidden = 3072;
        let fraction = 16;
        let input: Vec<_> = (0..rows * width)
            .map(|i| ((i * 97) % 131071) as i32 - 65535)
            .collect();
        let make_matrix = |seed: usize| -> Vec<i32> {
            (0..width * hidden)
                .map(|i| ((i * seed + 19) % 255) as i32 - 127)
                .collect()
        };
        let up_matrix = make_matrix(13);
        let gate_matrix = make_matrix(17);
        let down_matrix = make_matrix(23);
        for trial in 0..4 {
            let start = Instant::now();
            let mut p = gpu.program().unwrap();
            let x = p.integers(&input).unwrap();
            let up_weights = p.integers(&up_matrix).unwrap();
            let gate_weights = p.integers(&gate_matrix).unwrap();
            let down_weights = p.integers(&down_matrix).unwrap();
            let up_bias = p.integers(&vec![0; hidden]).unwrap();
            let down_bias = p.integers(&vec![0; width]).unwrap();
            let lut = p.integers(&vec![0; 2048]).unwrap();
            let model = Mlp {
                up: Affine {
                    weights: up_weights,
                    bias: up_bias,
                    input: width,
                    output: hidden,
                },
                gate: Some(Affine {
                    weights: gate_weights,
                    bias: up_bias,
                    input: width,
                    output: hidden,
                }),
                down: Affine {
                    weights: down_weights,
                    bias: down_bias,
                    input: hidden,
                    output: width,
                },
                activation: Activation {
                    correction: lut,
                    lower: -1024,
                },
            };
            let _trace = p.mlp(x, rows, fraction, &model).unwrap();
            let record = start.elapsed();
            let output = p.execute(&[]).unwrap();
            if trial > 0 {
                csv.push_str(&format!(
                    "gated_mlp_{rows}_rows,{},{trial},{:.6},{:.6},{:.6},{},{}\n",
                    rows * width,
                    record.as_secs_f64() * 1000.,
                    output.wall_time.as_secs_f64() * 1000.,
                    output.gpu_time.as_secs_f64() * 1000.,
                    output.dispatches,
                    output.submissions
                ));
            }
            let start = Instant::now();
            let mut p = gpu.program().unwrap();
            let x = p.integers(&input).unwrap();
            let gain = p.integers(&vec![1 << fraction; width]).unwrap();
            let bias = p.integers(&vec![0; width]).unwrap();
            let _norm = p
                .normalize(
                    x,
                    rows,
                    width,
                    fraction,
                    &Normalization {
                        gain,
                        bias,
                        epsilon: 1,
                        centered: false,
                    },
                )
                .unwrap();
            let record = start.elapsed();
            let output = p.execute(&[]).unwrap();
            if trial > 0 {
                csv.push_str(&format!(
                    "rmsnorm_{rows}_rows,{},{trial},{:.6},{:.6},{:.6},{},{}\n",
                    rows * width,
                    record.as_secs_f64() * 1000.,
                    output.wall_time.as_secs_f64() * 1000.,
                    output.gpu_time.as_secs_f64() * 1000.,
                    output.dispatches,
                    output.submissions
                ));
            }
        }
    }
    // Synthetic Qwen3-shaped GQA arithmetic, including every tile submission.
    for rows in [128usize, 256] {
        use akita_gpu_prover::{Affine, Attention, Normalization, Rotary};
        for trial in 0..4 {
            let start = Instant::now();
            let mut p = gpu.program().unwrap();
            let x = p
                .integers(
                    &(0..rows * 1024)
                        .map(|i| ((i * 37) % 65535) as i32 - 32767)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let mut affine = |input, output, seed| {
                let matrix = (0..input * output)
                    .map(|i| ((i * seed + 11) % 127) as i32 - 63)
                    .collect::<Vec<_>>();
                Affine {
                    weights: p.integers(&matrix).unwrap(),
                    bias: p.integers(&vec![0; output]).unwrap(),
                    input,
                    output,
                }
            };
            let queries = affine(1024, 2048, 7);
            let keys = affine(1024, 1024, 11);
            let values = affine(1024, 1024, 13);
            let output = affine(2048, 1024, 17);
            let gain = p.integers(&vec![65536; 128]).unwrap();
            let bias = p.integers(&vec![0; 128]).unwrap();
            let norm = || Normalization {
                gain,
                bias,
                epsilon: 1,
                centered: false,
            };
            let mut table = (0..256)
                .map(|i| (65536. * (-(i as f64) / 16.).exp()).round() as i32)
                .collect::<Vec<_>>();
            table[254] = 0;
            table[255] = 0;
            let tables = p.softmax_tables(&table, &table, 65536, rows).unwrap();
            let cos = p.integers(&vec![65536; rows * 64]).unwrap();
            let sin = p.integers(&vec![0; rows * 64]).unwrap();
            let weights = Attention {
                queries,
                keys,
                values,
                output,
                query_heads: 16,
                kv_heads: 8,
                head_width: 128,
                query_norm: Some(norm()),
                key_norm: Some(norm()),
                rotary: Some(Rotary { cos, sin }),
                tables,
                scale: 5793,
                causal: true,
            };
            let mut wall = std::time::Duration::ZERO;
            let mut gpu_time = std::time::Duration::ZERO;
            let mut dispatches = 0;
            let mut submissions = 0;
            p.attention(x, rows, 16, &weights, |p, tile| {
                for t in [
                    tile.scores.values,
                    tile.probabilities,
                    tile.shifts,
                    tile.product.values,
                ] {
                    p.retire(t)?;
                }
                let report = p.flush(&[])?;
                wall += report.wall_time;
                gpu_time += report.gpu_time;
                dispatches += report.dispatches;
                submissions += report.submissions;
                Ok(())
            })
            .unwrap();
            let report = p.execute(&[]).unwrap();
            wall += report.wall_time;
            gpu_time += report.gpu_time;
            dispatches += report.dispatches;
            submissions += report.submissions;
            let record = start.elapsed() - wall;
            if trial > 0 {
                csv.push_str(&format!("tiled_attention_{rows}_rows,{},{trial},{:.6},{:.6},{:.6},{dispatches},{submissions}\n", rows * 1024, record.as_secs_f64() * 1000., wall.as_secs_f64() * 1000., gpu_time.as_secs_f64() * 1000.));
            }
        }
    }
    for trial in 0..6 {
        let start = Instant::now();
        let mut p = gpu.program().unwrap();
        let mut transcript = p
            .transcript(b"resident-range-timing", b"basis=8;loss=5")
            .unwrap();
        let source = p
            .digits(&(0..n).map(|i| (i % 8) as i8 - 4).collect::<Vec<_>>())
            .unwrap();
        let (anchor, _) = p
            .challenges(&mut transcript, n.ilog2() as usize, 2)
            .unwrap();
        let proof = p
            .digit_range_leaf(&mut transcript, source, anchor, 8)
            .unwrap();
        let record = start.elapsed();
        let output = p.execute(&[proof.evaluation.value]).unwrap();
        if trial > 0 {
            csv.push_str(&format!(
                "eq_range_leaf,{n},{trial},{:.6},{:.6},{:.6},{},{}\n",
                record.as_secs_f64() * 1000.,
                output.wall_time.as_secs_f64() * 1000.,
                output.gpu_time.as_secs_f64() * 1000.,
                output.dispatches,
                output.submissions
            ));
        }
    }
    {
        use akita_gpu_prover::{Affine, Evaluation};
        let (rows, cols, width) = (256usize, 1024usize, 3072usize);
        let mut p = gpu.program().unwrap();
        let input = p
            .integers(
                &(0..rows * cols)
                    .map(|i| (i % 65535) as i32 - 32767)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let weights = Affine {
            input: cols,
            output: width,
            weights: p
                .integers(
                    &(0..width * cols)
                        .map(|i| (i % 255) as i32 - 127)
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
            bias: p.integers(&vec![0; width]).unwrap(),
        };
        let trace = p.affine(input, rows, &weights, 16).unwrap();
        let anchor = p
            .fields(&vec![
                F::from_i64(7);
                rows.ilog2() as usize
                    + width.next_power_of_two().ilog2() as usize
            ])
            .unwrap();
        let value = p
            .matrix_evaluation(trace.values, [rows, width], anchor)
            .unwrap();
        p.flush(&[]).unwrap();
        for trial in 0..4 {
            let start = Instant::now();
            let mut transcript = p
                .transcript(
                    b"projection-reverse-timing",
                    b"fixed-point;256x1024x3072;pending-PCS",
                )
                .unwrap();
            let proof = p
                .projection_reverse(
                    &mut transcript,
                    input,
                    &weights,
                    trace,
                    Evaluation {
                        point: anchor,
                        value,
                    },
                    16,
                )
                .unwrap();
            let record = start.elapsed();
            let output = p.flush(&[proof.input.value]).unwrap();
            if trial > 0 {
                csv.push_str(&format!(
                    "projection_reverse_256_rows,{},{trial},{:.6},{:.6},{:.6},{},{}\n",
                    rows * cols,
                    record.as_secs_f64() * 1000.,
                    output.wall_time.as_secs_f64() * 1000.,
                    output.gpu_time.as_secs_f64() * 1000.,
                    output.dispatches,
                    output.submissions
                ));
            }
        }
    }
    std::fs::create_dir_all("measurements").unwrap();
    std::fs::write("measurements/resident-rewrite.csv", &csv).unwrap();
    eprintln!("{csv}");
}

#[test]
fn streaming_windows_preserve_gpu_transcript_and_reclaim_only_retired_inputs() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let mut transcript = p
        .transcript(b"streaming", b"explicit-window-boundary")
        .unwrap();
    let a = p.fields(&[F::from_u64(7), F::from_u64(11)]).unwrap();
    p.send_fields(&mut transcript, a).unwrap();
    let (first, _) = p.challenges(&mut transcript, 2, 2).unwrap();
    p.retire(a).unwrap();
    let one = p.flush(&[first]).unwrap();
    assert!(p.send_fields(&mut transcript, a).is_err());
    p.send_fields(&mut transcript, first).unwrap();
    let (second, _) = p.challenges(&mut transcript, 2, 2).unwrap();
    let two = p.flush(&[second]).unwrap();
    let mut q = gpu.program().unwrap();
    let mut t = q
        .transcript(b"streaming", b"explicit-window-boundary")
        .unwrap();
    let a = q.fields(&[F::from_u64(7), F::from_u64(11)]).unwrap();
    q.send_fields(&mut t, a).unwrap();
    let (first, _) = q.challenges(&mut t, 2, 2).unwrap();
    q.send_fields(&mut t, first).unwrap();
    let (second, _) = q.challenges(&mut t, 2, 2).unwrap();
    let all = q.execute(&[first, second]).unwrap();
    assert_eq!(one.outputs[0], all.outputs[0]);
    assert_eq!(two.outputs[0], all.outputs[1]);
    assert_eq!(one.submissions + two.submissions, 2);
    let mut p = gpu.program().unwrap();
    let a = p.integers(&[i32::MAX]).unwrap();
    let b = p.integers(&[1]).unwrap();
    let sum = p.add(a, b).unwrap();
    assert!(p.flush(&[sum]).is_err());
    assert!(p.add(a, b).is_err());
    assert!(p.flush(&[]).is_err());
}

#[test]
fn tiled_gqa_softmax_and_rotary_execute_with_bounded_streaming_windows() {
    use akita_gpu_prover::{Affine, Attention, Rotary};
    let gpu = Gpu::new().unwrap();
    let tokens = 35;
    let input: Vec<i32> = (0..tokens * 4)
        .map(|i| ((i * 7) % 23) as i32 - 11)
        .collect();
    let table = [8, 4, 2, 1, 0, 0, 0, 0];
    for causal in [false, true] {
        let mut p = gpu.program().unwrap();
        let x = p.integers(&input).unwrap();
        let identity: Vec<_> = (0..16)
            .map(|i| if i / 4 == i % 4 { 4 } else { 0 })
            .collect();
        let qw = p.integers(&identity).unwrap();
        let qb = p.integers(&[0; 4]).unwrap();
        let kw = p.integers(&[4, 0, 0, 0, 0, 4, 0, 0]).unwrap();
        let vw = p.integers(&[0, 0, 4, 0, 0, 0, 0, 4]).unwrap();
        let bias = p.integers(&[0; 2]).unwrap();
        let cos: Vec<_> = (0..tokens)
            .map(|i| if i % 2 == 0 { 4 } else { 0 })
            .collect();
        let sin: Vec<_> = (0..tokens)
            .map(|i| if i % 2 == 0 { 0 } else { 4 })
            .collect();
        let cos_gpu = p.integers(&cos).unwrap();
        let sin_gpu = p.integers(&sin).unwrap();
        let tables = p.softmax_tables(&table, &table, 8, tokens).unwrap();
        let model = Attention {
            queries: Affine {
                weights: qw,
                bias: qb,
                input: 4,
                output: 4,
            },
            keys: Affine {
                weights: kw,
                bias,
                input: 4,
                output: 2,
            },
            values: Affine {
                weights: vw,
                bias,
                input: 4,
                output: 2,
            },
            output: Affine {
                weights: qw,
                bias: qb,
                input: 4,
                output: 4,
            },
            query_heads: 2,
            kv_heads: 1,
            head_width: 2,
            query_norm: None,
            key_norm: None,
            rotary: Some(Rotary {
                cos: cos_gpu,
                sin: sin_gpu,
            }),
            tables,
            scale: 3,
            causal,
        };
        let mut windows = 0;
        let trace = p
            .attention(x, tokens, 2, &model, |p, tile| {
                p.retire(tile.scores.values)?;
                p.retire(tile.probabilities)?;
                p.retire(tile.shifts)?;
                p.retire(tile.product.values)?;
                p.flush(&[])?;
                windows += 1;
                Ok(())
            })
            .unwrap();
        let got = p.execute(&[trace.output.values]).unwrap();
        assert_eq!(windows, 2);
        let rotate = |row: usize, head: usize| -> [i32; 2] {
            let a = input[4 * row + 2 * head];
            let b = input[4 * row + 2 * head + 1];
            [
                ((a as i128 * cos[row] as i128 - b as i128 * sin[row] as i128) >> 2) as i32,
                ((b as i128 * cos[row] as i128 + a as i128 * sin[row] as i128) >> 2) as i32,
            ]
        };
        let mut expected = vec![0; tokens * 4];
        for row in 0..tokens {
            for head in 0..2 {
                let count = if causal { row + 1 } else { tokens };
                let q = rotate(row, head);
                let scores: Vec<i32> = (0..count)
                    .map(|col| {
                        let k = rotate(col, 0);
                        (((q[0] as i128 * k[0] as i128 + q[1] as i128 * k[1] as i128) * 3) >> 4)
                            as i32
                    })
                    .collect();
                let maximum = *scores.iter().max().unwrap();
                let shift = (maximum as i64..=maximum as i64 + 7)
                    .find(|&shift| {
                        scores
                            .iter()
                            .map(|&s| table[(shift - s as i64).min(7) as usize] as i64)
                            .sum::<i64>()
                            <= 8
                    })
                    .unwrap();
                for channel in 0..2 {
                    let sum: i128 = scores
                        .iter()
                        .enumerate()
                        .map(|(col, &s)| {
                            table[(shift - s as i64).min(7) as usize] as i128
                                * input[col * 4 + 2 + channel] as i128
                        })
                        .sum();
                    expected[row * 4 + head * 2 + channel] = (sum >> 2) as i32;
                }
            }
        }
        assert_eq!(integers(&got.outputs[0]), expected);
    }
}

#[test]
fn normalization_signed_quotients_become_compact_onehot_without_field_arrays() {
    use akita_gpu_prover::Normalization;
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let input = [-3, 2, 7, -11];
    let x = p.integers(&input).unwrap();
    let gain = p.integers(&[16384; 4]).unwrap();
    let bias = p.integers(&[0; 4]).unwrap();
    let trace = p
        .normalize(
            x,
            1,
            4,
            14,
            &Normalization {
                gain,
                bias,
                epsilon: 3,
                centered: false,
            },
        )
        .unwrap();
    let range = p.range_addresses(trace.quotient, 63, true).unwrap();
    let result = p.execute(&[range]).unwrap();
    let addresses: Vec<_> = result.outputs[0]
        .iter()
        .flat_map(|&w| w.to_le_bytes())
        .collect();
    let root = (((input.iter().map(|&x| (x as i128).pow(2)).sum::<i128>() / 4 + 3) as u128).isqrt())
        as i128;
    let expected: Vec<u8> = input
        .iter()
        .flat_map(|&x| {
            let q = ((x as i128) << 14).div_euclid(root);
            let encoded = (q + (1i128 << 62)) as u64;
            (0..16).map(move |digit| ((encoded >> (4 * digit)) & 15) as u8)
        })
        .collect();
    assert_eq!(addresses, expected);
}

#[test]
fn qk_uses_compact_u64_for_large_fractional_remainders() {
    use akita_gpu_prover::{Affine, Attention};
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let values = [(1 << 26) + 3, (1 << 26) + 7];
    let input = p.integers(&values).unwrap();
    let weights = p.integers(&[1 << 30, 0, 0, 1 << 30]).unwrap();
    let bias = p.integers(&[0; 2]).unwrap();
    let affine = || Affine {
        weights,
        bias,
        input: 2,
        output: 2,
    };
    let tables = p
        .softmax_tables(&[1, 1, 0, 0], &[1, 1, 0, 0], 1, 1)
        .unwrap();
    let attention = Attention {
        queries: affine(),
        keys: affine(),
        values: affine(),
        output: affine(),
        query_heads: 1,
        kv_heads: 1,
        head_width: 2,
        query_norm: None,
        key_norm: None,
        rotary: None,
        tables,
        scale: 1 << 30,
        causal: true,
    };
    let mut actual = Vec::new();
    let _trace = p
        .attention(input, 1, 30, &attention, |p, tile| {
            let addresses = p.range_addresses(tile.scores.remainders, 60, false)?;
            let output = p.flush(&[tile.scores.values, tile.scores.remainders, addresses])?;
            actual = output.outputs;
            Ok(())
        })
        .unwrap();
    let _ = p.execute(&[]).unwrap();
    let raw = values.iter().map(|&x| x as i128 * x as i128).sum::<i128>() * (1i128 << 30);
    let remainder = (raw & ((1i128 << 60) - 1)) as u64;
    assert!(remainder > u32::MAX as u64);
    assert_eq!(integers(&actual[0]), [(raw >> 60) as i32]);
    assert_eq!(
        actual[1][0] as u64 | ((actual[1][1] as u64) << 32),
        remainder
    );
    let addresses: Vec<_> = actual[2]
        .iter()
        .flat_map(|&w| w.to_le_bytes())
        .take(15)
        .collect();
    assert_eq!(
        addresses,
        (0..15)
            .map(|i| ((remainder >> (4 * i)) & 15) as u8)
            .collect::<Vec<_>>()
    );
}

#[test]
fn two_layer_qwen3_body_follows_the_model_definition_across_windows() {
    use akita_gpu_prover::{
        Activation, Affine, Attention, AttentionTile, DecoderLayer, LayerForward, Mlp,
        Normalization, Program, Qwen3, Recorder, Result, Rotary,
    };
    struct Record {
        tiles: usize,
        layers: usize,
    }
    impl Recorder for Record {
        fn tile(&mut self, _: &mut Program<'_>, _: usize, _: &AttentionTile) -> Result<()> {
            self.tiles += 1;
            Ok(())
        }
        fn layer(&mut self, p: &mut Program<'_>, _: usize, _: &LayerForward) -> Result<()> {
            p.flush(&[])?;
            self.layers += 1;
            Ok(())
        }
    }
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let embeddings = [-3, 2, 1, 5, -4, -2, 7, 1];
    let table = p.integers(&embeddings).unwrap();
    let tokens = p.integers(&[0, 1, 2]).unwrap();
    let matrix = p.integers(&[4, 0, 0, 4]).unwrap();
    let bias = p.integers(&[0; 2]).unwrap();
    let gain = p.integers(&[4; 2]).unwrap();
    let cos = p.integers(&[4; 3]).unwrap();
    let sin = p.integers(&[0; 3]).unwrap();
    let corrections = p.integers(&[0; 8]).unwrap();
    let norm = || Normalization {
        gain,
        bias,
        epsilon: 1,
        centered: false,
    };
    let affine = || Affine {
        weights: matrix,
        bias,
        input: 2,
        output: 2,
    };
    let probabilities = [4, 2, 1, 0, 0, 0, 0, 0];
    let mut layers = Vec::new();
    for _ in 0..2 {
        let tables = p
            .softmax_tables(&probabilities, &probabilities, 4, 3)
            .unwrap();
        layers.push(DecoderLayer {
            attention_norm: norm(),
            attention: Attention {
                queries: affine(),
                keys: affine(),
                values: affine(),
                output: affine(),
                query_heads: 1,
                kv_heads: 1,
                head_width: 2,
                query_norm: Some(norm()),
                key_norm: Some(norm()),
                rotary: Some(Rotary { cos, sin }),
                tables,
                scale: 3,
                causal: true,
            },
            mlp_norm: norm(),
            mlp: Mlp {
                up: affine(),
                gate: Some(affine()),
                down: affine(),
                activation: Activation {
                    correction: corrections,
                    lower: -4,
                },
            },
        });
    }
    let model = Qwen3 {
        embeddings: table,
        layers,
        final_norm: norm(),
        width: 2,
        fraction: 2,
    };
    let mut record = Record {
        tiles: 0,
        layers: 0,
    };
    let output = p.qwen3_hidden(tokens, &model, &mut record).unwrap();
    let result = p.execute(&[output.values]).unwrap();
    let rms = |x: &[i32]| -> Vec<i32> {
        x.as_chunks::<2>()
            .0
            .iter()
            .flat_map(|row| {
                let var = row.iter().map(|&v| (v as i128).pow(2)).sum::<i128>() / 2 + 1;
                let root = (var as u128).isqrt() as i128;
                row.iter()
                    .map(move |&v| ((v as i128 * 4).div_euclid(root)) as i32)
            })
            .collect()
    };
    let mut x = embeddings[..6].to_vec();
    for _ in 0..2 {
        let v = rms(&x);
        let q = rms(&v);
        let mut attended = vec![0; 6];
        for row in 0..3 {
            let scores: Vec<_> = (0..=row)
                .map(|k| {
                    ((q[2 * row] as i128 * q[2 * k] as i128
                        + q[2 * row + 1] as i128 * q[2 * k + 1] as i128)
                        * 3)
                        >> 4
                })
                .collect();
            let maximum = *scores.iter().max().unwrap();
            let shift = (maximum..=maximum + 7)
                .find(|&shift| {
                    scores
                        .iter()
                        .map(|&s| probabilities[(shift - s).min(7) as usize] as i128)
                        .sum::<i128>()
                        <= 4
                })
                .unwrap();
            for c in 0..2 {
                attended[2 * row + c] = (scores
                    .iter()
                    .enumerate()
                    .map(|(k, &s)| {
                        probabilities[(shift - s).min(7) as usize] as i128 * v[2 * k + c] as i128
                    })
                    .sum::<i128>()
                    >> 2) as i32;
            }
        }
        let residual: Vec<_> = x.iter().zip(attended).map(|(&a, b)| a + b).collect();
        let feed = rms(&residual);
        x = residual
            .iter()
            .zip(feed)
            .map(|(&r, f)| r + ((f as i128 * f.max(0) as i128) >> 2) as i32)
            .collect();
    }
    assert_eq!(integers(&result.outputs[0]), rms(&x));
    assert_eq!(record.tiles, 2);
    assert_eq!(record.layers, 2);
}

fn reference_eq(point: &[F], address: usize) -> F {
    point.iter().enumerate().fold(F::one(), |w, (j, &r)| {
        w * if (address >> j) & 1 == 1 {
            r
        } else {
            F::one() - r
        }
    })
}
fn reference_matrix(values: &[i32], rows: usize, cols: usize, point: &[F]) -> F {
    let c = cols.next_power_of_two().ilog2() as usize;
    let mut sum = F::zero();
    for row in 0..rows {
        for col in 0..cols {
            sum += F::from_i64(values[row * cols + col] as i64)
                * reference_eq(&point[..c], col)
                * reference_eq(&point[c..], row);
        }
    }
    sum
}
#[test]
fn factored_polynomial_messages_match_native_channel_including_boolean_anchors() {
    use akita_params::{
        ChallengeFieldOrder, GrindingPlan, GrindingRun, GrindingSite, SumcheckProtocol,
    };
    use akita_transcript::{
        bind_instance, new_prover_channel, public_fields, send_field_group, ProtocolSiteId,
    };
    use akita_types::{GrindingReplay, ProverGrinding};
    let gpu = Gpu::new().unwrap();
    let session = b"eq-polynomial-resident";
    let descriptor = b"lsb-first;degree-and-polynomial-bound-by-test";
    let pow = |x: F, n: usize| (0..n).fold(F::one(), |a, _| a * x);
    for degree in [1usize, 2, 4] {
        for boolean in [false, true] {
            let n = 512;
            let anchor: Vec<_> = (0..9)
                .map(|j| {
                    if boolean {
                        F::from_u64((j % 2) as u64)
                    } else {
                        F::from_i64(3 * j as i64 - 11)
                    }
                })
                .collect();
            let polynomial: Vec<_> = (0..=degree)
                .map(|j| F::from_i64(7 * j as i64 - 9))
                .collect();
            let source: Vec<_> = (0..n).map(|i| F::from_i64((i % 23) as i64 - 11)).collect();
            let value = |x: F| polynomial.iter().rev().fold(F::zero(), |y, &c| y * x + c);
            let mut claim = source.iter().enumerate().fold(F::zero(), |sum, (i, &x)| {
                sum + reference_eq(&anchor, i) * value(x)
            });
            let mut p = gpu.program().unwrap();
            let mut transcript = p.transcript(session, descriptor).unwrap();
            let a = p.fields(&source).unwrap();
            let poly = p.fields(&polynomial).unwrap();
            let tau = p.fields(&anchor).unwrap();
            let initial = p.fields(&[claim]).unwrap();
            p.send_fields(&mut transcript, poly).unwrap();
            p.send_fields(&mut transcript, tau).unwrap();
            let proof = p
                .polynomial_sumcheck(&mut transcript, a, poly, tau, initial, (degree + 1) as u64)
                .unwrap();
            let outputs: Vec<_> = proof
                .messages
                .iter()
                .map(|w| w.storage)
                .chain([proof.evaluation.point, proof.evaluation.value, proof.claim])
                .collect();
            let got = p.execute(&outputs).unwrap();
            let site = |round| GrindingSite::SumcheckRound {
                protocol: SumcheckProtocol::Stage1,
                level: 0,
                stage: 0,
                round,
            };
            let order =
                ChallengeFieldOrder::from_field(128, 1, u128::MAX - 0xffffa7f7 + 1).unwrap();
            let plan = GrindingPlan::new(
                (0..9)
                    .map(|j| {
                        GrindingRun::proof_of_work(site(j), (degree + 1) as u64, order).unwrap()
                    })
                    .collect(),
                order,
            )
            .unwrap();
            let mut channel = new_prover_channel(session);
            bind_instance(&mut channel, descriptor).unwrap();
            for values in [&polynomial[..], &anchor[..]] {
                public_fields(
                    &mut channel,
                    ProtocolSiteId::default(),
                    &native_values(values),
                )
                .unwrap();
            }
            public_fields(
                &mut channel,
                ProtocolSiteId::default(),
                &native_values(&[claim]),
            )
            .unwrap();
            let mut grinding = ProverGrinding::new(&mut channel, &plan);
            let mut current = source.clone();
            let mut points = Vec::new();
            let mut bytes = Vec::new();
            for round in 0..9 {
                let mut coefficients = vec![F::zero(); degree + 1];
                for (i, pair) in current.as_chunks::<2>().0.iter().enumerate() {
                    let x = pair[0];
                    let dx = pair[1] - x;
                    let weight = reference_eq(&anchor[round + 1..], i);
                    for (k, coefficient) in coefficients.iter_mut().enumerate() {
                        for (j, &factor) in polynomial.iter().enumerate().skip(k) {
                            let choose = (0..k).fold(1usize, |v, a| v * (j - a) / (a + 1));
                            *coefficient += weight
                                * factor
                                * F::from_u64(choose as u64)
                                * pow(x, j - k)
                                * pow(dx, k);
                        }
                    }
                }
                let omitted = claim
                    - anchor[round]
                        * coefficients[1..]
                            .iter()
                            .copied()
                            .fold(F::zero(), |a, b| a + b);
                assert_eq!(omitted, coefficients[0]);
                send_field_group(
                    grinding.state_mut(),
                    ProtocolSiteId::default(),
                    &native_values(&coefficients[1..]),
                )
                .unwrap();
                let r = F::from_u128(
                    grinding
                        .grinded_ext_challenge::<NativeField>(site(round as u32))
                        .unwrap()
                        .to_canonical_u128(),
                );
                claim = coefficients.iter().rev().fold(F::zero(), |a, &c| a * r + c);
                current = current
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| pair[0] + r * (pair[1] - pair[0]))
                    .collect();
                points.push(r);
                bytes.extend(proof.messages[round].bytes(&got.outputs[round]).unwrap());
            }
            grinding.finish().unwrap();
            assert_eq!(bytes, channel.narg_string());
            assert_eq!(fields(&got.outputs[9]), points);
            assert_eq!(fields(&got.outputs[10]), current);
            assert_eq!(fields(&got.outputs[11]), [claim]);
            assert_eq!(claim, value(current[0]));
            assert_eq!(got.submissions, 1);
        }
    }
}
#[test]
fn digit_range_leaf_carries_virtual_image_and_rejects_invalid_digits() {
    let gpu = Gpu::new().unwrap();
    for basis in [4u32, 8] {
        for bad in [false, true] {
            let mut p = gpu.program().unwrap();
            let mut transcript = p
                .transcript(b"range-leaf", b"basis-4-or-8;stage2-required")
                .unwrap();
            let data: Vec<_> = (0..1024)
                .map(|i| {
                    if bad {
                        basis as i8
                    } else {
                        (i % basis as usize) as i8 - (basis / 2) as i8
                    }
                })
                .collect();
            let source = p.digits(&data).unwrap();
            let anchor = p.fields(&[F::from_i64(7); 10]).unwrap();
            p.send_fields(&mut transcript, anchor).unwrap();
            let proof = p
                .digit_range_leaf(&mut transcript, source, anchor, basis)
                .unwrap();
            let result = p.execute(&[proof.evaluation.point, proof.evaluation.value]);
            if bad {
                assert!(matches!(result, Err(Error::Arithmetic(32))));
                continue;
            }
            let got = result.unwrap();
            let point = fields(&got.outputs[0]);
            let image = data.iter().enumerate().fold(F::zero(), |sum, (i, &x)| {
                sum + reference_eq(&point, i) * F::from_i64(x as i64 * (x as i64 + 1))
            });
            assert_eq!(fields(&got.outputs[1]), [image]);
            assert_eq!(got.submissions, 1);
        }
    }
}
#[test]
fn two_projection_claims_chain_without_hidden_commitments_or_readbacks() {
    use akita_gpu_prover::{Affine, Evaluation};
    let gpu = Gpu::new().unwrap();
    let (rows, input, hidden, output, fraction) = (4usize, 5usize, 3usize, 6usize, 30u32);
    let data: Vec<_> = (0..rows * input)
        .map(|i| match i % 4 {
            0 => i32::MIN,
            1 => i32::MAX,
            _ => i as i32 - 7,
        })
        .collect();
    let w1: Vec<_> = (0..hidden * input).map(|i| (i % 7) as i32 - 3).collect();
    let w2: Vec<_> = (0..output * hidden).map(|i| (i % 11) as i32 - 5).collect();
    let b1: Vec<_> = (0..hidden).map(|i| i as i32 - 2).collect();
    let b2: Vec<_> = (0..output).map(|i| i as i32 - 4).collect();
    let forward = |x: &[i32], w: &[i32], bias: &[i32], cols: usize| -> (Vec<i32>, Vec<i32>) {
        let mut y = Vec::new();
        let mut rem = Vec::new();
        for row in x.chunks_exact(cols) {
            for (j, &b) in bias.iter().enumerate() {
                let raw: i128 = row
                    .iter()
                    .zip(&w[j * cols..(j + 1) * cols])
                    .map(|(&x, &w)| x as i128 * w as i128)
                    .sum();
                y.push((raw >> fraction) as i32 + b);
                rem.push((raw & ((1i128 << fraction) - 1)) as i32);
            }
        }
        (y, rem)
    };
    let (middle, r1) = forward(&data, &w1, &b1, input);
    let (last, r2) = forward(&middle, &w2, &b2, hidden);
    let point: Vec<_> = (0..5)
        .map(|i| F::from_u128((1u128 << 126) + 19 * i + 3))
        .collect();
    let claim = reference_matrix(&last, rows, output, &point);
    for bad in [false, true] {
        let mut p = gpu.program().unwrap();
        let mut transcript = p
            .transcript(
                b"projection-chain",
                b"two-affines;remainder-authentication-pending",
            )
            .unwrap();
        let x = p.integers(&data).unwrap();
        let first = Affine {
            weights: p.integers(&w1).unwrap(),
            bias: p.integers(&b1).unwrap(),
            input,
            output: hidden,
        };
        let second = Affine {
            weights: p.integers(&w2).unwrap(),
            bias: p.integers(&b2).unwrap(),
            input: hidden,
            output,
        };
        let t1 = p.affine(x, rows, &first, fraction).unwrap();
        let t2 = p.affine(t1.values, rows, &second, fraction).unwrap();
        let anchor = p.fields(&point).unwrap();
        let value = p.fields(&[claim + F::from_u64(bad as u64)]).unwrap();
        p.send_fields(&mut transcript, anchor).unwrap();
        p.send_fields(&mut transcript, value).unwrap();
        let back2 = p
            .projection_reverse(
                &mut transcript,
                t1.values,
                &second,
                t2,
                Evaluation {
                    point: anchor,
                    value,
                },
                fraction,
            )
            .unwrap();
        let back1 = p
            .projection_reverse(&mut transcript, x, &first, t1, back2.input, fraction)
            .unwrap();
        let got = p.execute(&[
            back1.input.point,
            back1.input.value,
            back1.weight.point,
            back1.weight.value,
            back1.remainder.point,
            back1.remainder.value,
            back2.remainder.value,
            back2.weight.point,
            back2.weight.value,
        ]);
        if bad {
            assert!(matches!(got, Err(Error::Arithmetic(32))));
            continue;
        }
        let got = got.unwrap();
        assert_eq!(
            fields(&got.outputs[1]),
            [reference_matrix(
                &data,
                rows,
                input,
                &fields(&got.outputs[0])
            )]
        );
        assert_eq!(
            fields(&got.outputs[3]),
            [reference_matrix(
                &w1,
                hidden,
                input,
                &fields(&got.outputs[2])
            )]
        );
        assert_eq!(
            fields(&got.outputs[5]),
            [reference_matrix(
                &r1,
                rows,
                hidden,
                &fields(&got.outputs[4])
            )]
        );
        assert_eq!(
            fields(&got.outputs[6]),
            [reference_matrix(&r2, rows, output, &point)]
        );
        assert_eq!(
            fields(&got.outputs[8]),
            [reference_matrix(
                &w2,
                output,
                hidden,
                &fields(&got.outputs[7])
            )]
        );
        assert_eq!(got.submissions, 1);
    }
}

#[test]
fn fused_relation_uses_native_cubic_wire_and_true_restricted_equality_mle() {
    use akita_gpu_prover::Relation;
    use akita_params::{
        ChallengeFieldOrder, GrindingPlan, GrindingRun, GrindingSite, SumcheckProtocol,
    };
    use akita_transcript::{
        bind_instance, new_verifier_channel, public_fields, receive_field_group, ProtocolSiteId,
    };
    use akita_types::{GrindingReplay, VerifierGrinding};
    let gpu = Gpu::new().unwrap();
    let session = b"fused-relation-native-replay";
    let descriptor = b"wR+eq*(gamma+rho*support)*w*(w+1);two-intervals";
    for support in [vec![], vec![(7usize, 31usize)], vec![(7, 31), (300, 400)]] {
        let inside = |i| support.iter().any(|&(lo, hi)| lo <= i && i < hi);
        let source: Vec<i8> = (0..512)
            .map(|i| {
                if inside(i) {
                    -(i as i8 & 1)
                } else {
                    (i % 8) as i8 - 4
                }
            })
            .collect();
        let linear: Vec<_> = (0..512)
            .map(|i| F::from_i64((i % 29) as i64 - 14))
            .collect();
        let anchor: Vec<_> = (0..9).map(|j| F::from_i64(3 * j - 7)).collect();
        let gamma = F::from_u64(13);
        let rho = F::from_i64(-17);
        let range = source.iter().enumerate().fold(F::zero(), |s, (i, &w)| {
            s + reference_eq(&anchor, i) * F::from_i64(w as i64 * (w as i64 + 1))
        });
        let target = source
            .iter()
            .zip(&linear)
            .fold(F::zero(), |s, (&w, &r)| s + F::from_i64(w as i64) * r);
        let initial = gamma * range + target;
        let statement: Vec<_> = anchor
            .iter()
            .copied()
            .chain([gamma, rho, range, target])
            .collect();
        let mut p = gpu.program().unwrap();
        let mut transcript = p.transcript(session, descriptor).unwrap();
        let bind = p.fields(&statement).unwrap();
        p.send_fields(&mut transcript, bind).unwrap();
        let digits = p.digits(&source).unwrap();
        let relation = Relation {
            weights: p.fields(&linear).unwrap(),
            anchor: p.fields(&anchor).unwrap(),
            range_image: p.fields(&[range]).unwrap(),
            target: p.fields(&[target]).unwrap(),
            gamma: p.fields(&[gamma]).unwrap(),
            rho: p.fields(&[rho]).unwrap(),
            support: support.clone(),
        };
        let proof = p
            .relation_sumcheck(&mut transcript, digits, &relation)
            .unwrap();
        let output: Vec<_> = proof
            .messages
            .iter()
            .map(|w| w.storage)
            .chain([
                proof.witness.point,
                proof.witness.value,
                proof.linear.value,
                proof.claim,
            ])
            .collect();
        let got = p.execute(&output).unwrap();
        let mut bytes = Vec::new();
        for (wire, raw) in proof.messages.iter().zip(&got.outputs) {
            bytes.extend(wire.bytes(raw).unwrap());
        }
        let site = |round| GrindingSite::SumcheckRound {
            protocol: SumcheckProtocol::Stage2,
            level: 0,
            stage: 0,
            round,
        };
        let order = ChallengeFieldOrder::from_field(128, 1, u128::MAX - 0xffffa7f7 + 1).unwrap();
        let plan = GrindingPlan::new(
            (0..9)
                .map(|j| GrindingRun::proof_of_work(site(j), 3, order).unwrap())
                .collect(),
            order,
        )
        .unwrap();
        let verify = |bytes: &[u8]| -> bool {
            let result = (|| -> std::result::Result<Vec<F>, ()> {
                let mut channel = new_verifier_channel(session, bytes);
                bind_instance(&mut channel, descriptor).map_err(|_| ())?;
                public_fields(
                    &mut channel,
                    ProtocolSiteId::default(),
                    &native_values(&statement),
                )
                .map_err(|_| ())?;
                public_fields(
                    &mut channel,
                    ProtocolSiteId::default(),
                    &native_values(&[initial]),
                )
                .map_err(|_| ())?;
                let mut replay = VerifierGrinding::new(&mut channel, &plan);
                let mut claim = initial;
                let mut point = Vec::new();
                for j in 0..9 {
                    let q = receive_field_group::<NativeField>(
                        replay.state_mut(),
                        ProtocolSiteId::default(),
                        3,
                    )
                    .map_err(|_| ())?;
                    let q: Vec<_> = q
                        .iter()
                        .map(|x| F::from_u128(x.to_canonical_u128()))
                        .collect();
                    let r = F::from_u128(
                        replay
                            .grinded_ext_challenge::<NativeField>(site(j))
                            .map_err(|_| ())?
                            .to_canonical_u128(),
                    );
                    let q1 = claim - q[0] - q[0] - q[1] - q[2];
                    claim = q[0] + r * (q1 + r * (q[1] + r * q[2]));
                    point.push(r);
                }
                let eof = replay.finish().map_err(|_| ())?;
                eof.check_eof(channel).map_err(|_| ())?;
                let mut w = F::zero();
                let mut r = F::zero();
                let mut weight = F::zero();
                for i in 0..512 {
                    let eq = reference_eq(&point, i);
                    w += eq * F::from_i64(source[i] as i64);
                    r += eq * linear[i];
                    weight += eq
                        * reference_eq(&anchor, i)
                        * (gamma + if inside(i) { rho } else { F::zero() });
                }
                if claim != w * r + weight * w * (w + F::one()) {
                    return Err(());
                }
                Ok(point)
            })();
            result.is_ok()
        };
        assert!(verify(&bytes));
        let mut altered = bytes.clone();
        altered[0] ^= 1;
        assert!(!verify(&altered));
        assert!(!verify(&bytes[..bytes.len() - 1]));
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(!verify(&extra));
        let point = fields(&got.outputs[9]);
        let w = source.iter().enumerate().fold(F::zero(), |s, (i, &w)| {
            s + reference_eq(&point, i) * F::from_i64(w as i64)
        });
        assert_eq!(fields(&got.outputs[10]), [w]);
        let r = linear
            .iter()
            .enumerate()
            .fold(F::zero(), |s, (i, &r)| s + reference_eq(&point, i) * r);
        assert_eq!(fields(&got.outputs[11]), [r]);
        assert_eq!(got.submissions, 1);
        if !support.is_empty() {
            let mut p = gpu.program().unwrap();
            let mut t = p.transcript(session, descriptor).unwrap();
            let mut bad = source.clone();
            bad[support[0].0] = 1;
            let bad_range = bad.iter().enumerate().fold(F::zero(), |s, (i, &w)| {
                s + reference_eq(&anchor, i) * F::from_i64(w as i64 * (w as i64 + 1))
            });
            let bad_target = bad
                .iter()
                .zip(&linear)
                .fold(F::zero(), |s, (&w, &r)| s + F::from_i64(w as i64) * r);
            let bad = p.digits(&bad).unwrap();
            let relation = Relation {
                weights: p.fields(&linear).unwrap(),
                anchor: p.fields(&anchor).unwrap(),
                range_image: p.fields(&[bad_range]).unwrap(),
                target: p.fields(&[bad_target]).unwrap(),
                gamma: p.fields(&[gamma]).unwrap(),
                rho: p.fields(&[rho]).unwrap(),
                support: support.clone(),
            };
            p.relation_sumcheck(&mut t, bad, &relation).unwrap();
            assert!(matches!(p.execute(&[]), Err(Error::Arithmetic(32))));
        }
    }
}

#[test]
fn catalog_root_commitment_checks_mixed_rings_slices_and_both_compression_maps() {
    use akita_gpu_prover::RootProfile;
    let profile = RootProfile::catalog(13, 2).unwrap();
    assert_eq!(profile.shape(), (13, 2));
    assert!(RootProfile::catalog(13, 1).is_err());
    assert!(RootProfile::catalog(16, 47).is_ok());
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let seed = [53; 32];
    let key = p.root_key(profile, seed).unwrap();
    let addresses: Vec<_> = (0..1024).map(|i| (i % 17) as u8).collect();
    let source = p.addresses(&addresses).unwrap();
    let committed = p.root_commit(&key, source).unwrap();
    let hints = committed.hints();
    let quotients = p.root_compression_quotients(&key, &committed).unwrap();
    let output: Vec<_> = [committed.payload]
        .into_iter()
        .chain(hints)
        .chain(quotients)
        .collect();
    let got = p.execute(&output).unwrap();
    assert_eq!(got.outputs[0].len(), 64);
    assert_eq!(got.submissions, 1);
    // Trusted catalog row: A=(rank1,width2,D512), B=(rank1,width688,D128),
    // two polynomials, eight blocks, four B slices, outer base8/depth43.
    let native = akita_types::derive_public_matrix_prefix::<NativeField>(
        688 * 128,
        &akita_types::AkitaSetupSeed::shake256_paged_v1(seed),
    );
    let public: Vec<_> = native
        .as_field_slice()
        .iter()
        .map(|x| F::from_u128(x.to_canonical_u128()))
        .collect();
    let small_product = |x: F, small: i8| {
        let mut n = small.unsigned_abs();
        let mut base = x;
        let mut result = F::zero();
        while n > 0 {
            if n & 1 == 1 {
                result += base;
            }
            base += base;
            n >>= 1;
        }
        if small < 0 {
            -result
        } else {
            result
        }
    };
    let image = |digits: &[i8], columns: usize, degree: usize| {
        let mut result = vec![F::zero(); digits.len() / columns];
        for (batch, source) in digits.chunks_exact(columns * degree).enumerate() {
            let out = &mut result[batch * degree..(batch + 1) * degree];
            for col in 0..columns {
                for i in 0..degree {
                    let digit = source[col * degree + i];
                    if digit == 0 {
                        continue;
                    }
                    for j in 0..degree {
                        let term = small_product(public[col * degree + j], digit);
                        if i + j >= degree {
                            out[i + j - degree] = out[i + j - degree] - term;
                        } else {
                            out[i + j] += term;
                        }
                    }
                }
            }
        }
        result
    };
    let bitmap: Vec<_> = addresses
        .iter()
        .flat_map(|&x| (0..16).map(move |j| i8::from(j == x)))
        .collect();
    let inner = image(&bitmap, 2, 512);
    assert_eq!(fields(&got.outputs[1]), inner);
    let prime = u128::MAX - 0xffffa7f7 + 1;
    let mut unsliced = vec![0i8; inner.len() * 43];
    for (index, &x) in inner.iter().enumerate() {
        let x = x.to_canonical_u128();
        let mut signed = if x > prime / 2 {
            -((prime - x) as i128)
        } else {
            x as i128
        };
        for digit in 0..43 {
            let residue = signed.rem_euclid(8);
            let d = if residue >= 4 { residue - 8 } else { residue };
            unsliced[((index / 128) * 43 + digit) * 128 + index % 128] = d as i8;
            signed = signed.div_euclid(8) + i128::from(residue >= 4);
        }
        assert_eq!(signed, 0);
    }
    let mut sliced = Vec::new();
    let block = 512 * 43;
    for slice in 0..4 {
        for poly in 0..2 {
            for b in 2 * slice..2 * slice + 2 {
                sliced.extend_from_slice(
                    &unsliced[(poly * 8 + b) * block..(poly * 8 + b + 1) * block],
                );
            }
        }
    }
    let unpack = |raw: &[u32]| {
        raw.iter()
            .flat_map(|w| w.to_le_bytes().map(|x| x as i8))
            .collect::<Vec<_>>()
    };
    assert_eq!(unpack(&got.outputs[3]), sliced);
    let outer = image(&sliced, 688, 128);
    assert_eq!(fields(&got.outputs[2]), outer);
    let binary = |values: &[F]| {
        (0..128)
            .flat_map(|bit| {
                values
                    .iter()
                    .map(move |&x| -((((-x).to_canonical_u128() >> bit) & 1) as i8))
            })
            .collect::<Vec<_>>()
    };
    let first_digits = binary(&outer);
    assert_eq!(unpack(&got.outputs[4]), first_digits);
    let first = image(&first_digits, 2048, 32);
    assert_eq!(fields(&got.outputs[6]), first);
    let second_digits = binary(&first);
    assert_eq!(unpack(&got.outputs[5]), second_digits);
    let payload = image(&second_digits, 256, 16);
    assert_eq!(fields(&got.outputs[0]), payload);
    for (digits, degree, result) in [(&first_digits, 32, 7), (&second_digits, 16, 8)] {
        let mut high = vec![F::zero(); degree];
        for (key, witness) in public.chunks_exact(degree).zip(digits.chunks_exact(degree)) {
            for (i, &digit) in witness.iter().enumerate() {
                assert!(matches!(digit, -1 | 0));
                if digit == -1 {
                    for (j, &coefficient) in key.iter().enumerate().skip(degree - i) {
                        high[i + j - degree] = high[i + j - degree] - coefficient;
                    }
                }
            }
        }
        assert_eq!(fields(&got.outputs[result]), high);
    }
}

#[test]
#[ignore = "explicit resident PCS component timing, not a complete opening"]
fn measure_complete_root_and_fused_relation() {
    use akita_gpu_prover::{Relation, RootProfile};
    use std::time::Instant;
    let gpu = Gpu::new().unwrap();
    let mut csv =
        String::from("case,elements,trial,record_ms,execute_ms,gpu_ms,dispatches,submissions\n");
    for (variables, polynomials) in [(13usize, 2usize), (16, 47)] {
        let profile = RootProfile::catalog(variables, polynomials).unwrap();
        let elements = (1usize << variables) * polynomials;
        let addresses: Vec<_> = (0..elements / 16).map(|i| (i % 17) as u8).collect();
        let mut p = gpu.program().unwrap();
        let start = Instant::now();
        let key = p.root_key(profile, [53; 32]).unwrap();
        let source = p.addresses(&addresses).unwrap();
        let mut transcript = p
            .transcript(
                b"root-timing",
                b"trusted-catalog;all-two-tier-and-compression-maps",
            )
            .unwrap();
        let record = start.elapsed();
        let output = p.flush(&[]).unwrap();
        csv.push_str(&format!(
            "root_key_{variables}_{polynomials},{elements},0,{:.6},{:.6},{:.6},{},{}\n",
            record.as_secs_f64() * 1000.,
            output.wall_time.as_secs_f64() * 1000.,
            output.gpu_time.as_secs_f64() * 1000.,
            output.dispatches,
            output.submissions
        ));
        for trial in 0..4 {
            let start = Instant::now();
            let commitment = p.root_commit(&key, source).unwrap();
            p.send_fields(&mut transcript, commitment.payload).unwrap();
            for hint in commitment.hints() {
                p.retire(hint).unwrap();
            }
            p.retire(commitment.payload).unwrap();
            let record = start.elapsed();
            let output = p.flush(&[]).unwrap();
            if trial > 0 {
                csv.push_str(&format!("root_commit_{variables}_{polynomials},{elements},{trial},{:.6},{:.6},{:.6},{},{}\n",record.as_secs_f64()*1000.,output.wall_time.as_secs_f64()*1000.,output.gpu_time.as_secs_f64()*1000.,output.dispatches,output.submissions));
            }
        }
        let commitment = p.root_commit(&key, source).unwrap();
        p.flush(&[]).unwrap();
        for trial in 0..4 {
            let start = Instant::now();
            let quotients = p.root_compression_quotients(&key, &commitment).unwrap();
            for quotient in quotients {
                p.retire(quotient).unwrap();
            }
            let record = start.elapsed();
            let output = p.flush(&[]).unwrap();
            if trial > 0 {
                csv.push_str(&format!("compression_quotients_{variables}_{polynomials},{elements},{trial},{:.6},{:.6},{:.6},{},{}\n",record.as_secs_f64()*1000.,output.wall_time.as_secs_f64()*1000.,output.gpu_time.as_secs_f64()*1000.,output.dispatches,output.submissions));
            }
        }
    }
    let n = 1usize << 20;
    let support = vec![(n / 4, n / 3), (n / 2, 3 * n / 4)];
    let data: Vec<i8> = (0..n)
        .map(|i| {
            if support.iter().any(|&(lo, hi)| lo <= i && i < hi) {
                -(i as i8 & 1)
            } else {
                (i % 8) as i8 - 4
            }
        })
        .collect();
    let linear: Vec<i8> = (0..n).map(|i| (i % 13) as i8 - 6).collect();
    let inverse_two = F::from_u128(((u128::MAX - 0xffffa7f7 + 1) >> 1) + 1);
    let weight = (0..20).fold(F::one(), |s, _| s * inverse_two);
    let range = data.iter().map(|&x| x as i64 * (x as i64 + 1)).sum::<i64>();
    let target = data
        .iter()
        .zip(&linear)
        .map(|(&x, &r)| x as i64 * r as i64)
        .sum::<i64>();
    for trial in 0..4 {
        let start = Instant::now();
        let mut p = gpu.program().unwrap();
        let mut transcript = p
            .transcript(
                b"fused-relation-timing",
                b"native-degree3;two-compression-intervals",
            )
            .unwrap();
        let digits = p.digits(&data).unwrap();
        let relation = Relation {
            weights: p.digits(&linear).unwrap(),
            anchor: p.fields(&[inverse_two; 20]).unwrap(),
            range_image: p.fields(&[weight * F::from_i64(range)]).unwrap(),
            target: p.fields(&[F::from_i64(target)]).unwrap(),
            gamma: p.fields(&[F::from_u64(7)]).unwrap(),
            rho: p.fields(&[F::from_u64(9)]).unwrap(),
            support: support.clone(),
        };
        let proof = p
            .relation_sumcheck(&mut transcript, digits, &relation)
            .unwrap();
        let record = start.elapsed();
        let output = p.execute(&[proof.witness.value]).unwrap();
        if trial > 0 {
            csv.push_str(&format!(
                "fused_stage2,{n},{trial},{:.6},{:.6},{:.6},{},{}\n",
                record.as_secs_f64() * 1000.,
                output.wall_time.as_secs_f64() * 1000.,
                output.gpu_time.as_secs_f64() * 1000.,
                output.dispatches,
                output.submissions
            ));
        }
    }
    std::fs::write("measurements/resident-pcs.csv", &csv).unwrap();
    eprintln!("{csv}");
}
