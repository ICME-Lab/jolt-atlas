use super::*;
use std::time::{Duration, Instant};

#[test]
#[ignore = "requires the pinned Qwen3-0.6B BF16 checkpoint"]
fn qwen3_matches_independent_fixed_point_forward() {
    let path = std::env::var_os("QWEN3_CHECKPOINT").expect("set QWEN3_CHECKPOINT");
    let metal = Metal::new().unwrap();
    let model = Qwen3::load(&metal, std::path::Path::new(&path)).unwrap();
    let tokens = [
        151644, 8948, 198, 2610, 525, 264, 11190, 18328, 13, 151645, 198, 151644, 872, 198, 3923,
        279, 3410, 4723, 304, 279, 21437, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668,
        271, 32,
    ];
    let trace = model.trace(&tokens, &[7, 31]).unwrap();
    assert_eq!(trace.selected, [198, 3974]);
    let bytes: Vec<_> = trace
        .residuals
        .iter()
        .flat_map(|buf| buf.read().into_iter().flat_map(u32::to_le_bytes))
        .collect();
    // SHA3 of the embedding and all layer outputs from the independent
    // NumPy evaluation of the stated Q14 equations on checkpoint c1899de.
    assert_eq!(
        sha3_digest(&bytes),
        [
            0x30, 0xe1, 0x34, 0x3d, 0x2b, 0x77, 0x44, 0xf9, 0x71, 0x0b, 0x12, 0xb5, 0x8e, 0x78,
            0x41, 0x1e, 0xdc, 0xaa, 0x52, 0x75, 0x53, 0x04, 0x2f, 0x5c, 0x3e, 0x25, 0x55, 0xbf,
            0x4b, 0xdd, 0x06, 0x16,
        ]
    );
    let prefix = model.trace(&tokens[..8], &[7]).unwrap();
    assert_eq!(prefix.selected, [198]);
    for (short, long) in prefix.residuals.iter().zip(&trace.residuals) {
        assert_eq!(short.read(), long.read()[..8 * QWEN_WIDTH]);
    }
}

#[test]
#[ignore = "requires the pinned Qwen3-0.6B BF16 checkpoint"]
fn qkv_reduction_matches_the_normalized_activation() {
    let path = std::env::var_os("QWEN3_CHECKPOINT").expect("set QWEN3_CHECKPOINT");
    let path = std::path::Path::new(&path);
    let metal = Metal::new().unwrap();
    let model = Qwen3::load(&metal, path).unwrap();
    let verifier = QwenVerifier::new(path).unwrap();
    let tokens = [
        151644, 8948, 198, 2610, 525, 264, 11190, 18328, 13, 151645, 198, 151644, 872,
    ];
    let trace = model.trace(&tokens, &[12]).unwrap();
    let session = b"qkv-real-qwen3-fixed-point";
    let token_points: [&[u128]; 3] = [&[0, 0, 1, 1], &[7, 23, 47, 53], &[11, 13, 17, 23]];
    let replay = model.replay_layer(&trace, 0, 12).unwrap();
    let q = [13; 11];
    let k = [29; 10];
    let v = [37; 10];
    let channels: [&[u128]; 3] = [&q, &k, &v];
    let start = Instant::now();
    let result = model
        .reduce_qkv(&replay, session, token_points, channels)
        .unwrap();
    let elapsed = start.elapsed();
    let statement = QkvStatement {
        layer: 0,
        session,
        position: 12,
        tokens: token_points,
        channels,
        rounded: result.rounded,
        remainder: result.remainder,
    };
    let start = Instant::now();
    let claim = verifier.verify_qkv(&statement, &result.proof).unwrap();
    let verify = start.elapsed();

    let x = trace.residuals[0].read();
    let norm = model.layers[0].attention_norm.read();
    let point = claim
        .channels
        .iter()
        .copied()
        .map(VerifyField)
        .collect::<Vec<_>>();
    let t = verify_eq(&point[10..]);
    let u = verify_eq(&point[..10]);
    let mut expected = VerifyField(0);
    for (row, &tw) in x.as_chunks::<1024>().0.iter().zip(&t) {
        let sum = row
            .iter()
            .map(|&x| (x as i32 as i64).unsigned_abs().pow(2))
            .sum::<u64>();
        let den = ((sum + 512) / 1024 + 268).isqrt() as i64;
        for ((&x, &w), &uw) in row.iter().zip(&norm).zip(&u) {
            let product = (x as i32 as i64) * (w as i32 as i64);
            let y = VerifyField(((product.unsigned_abs() + den as u64 / 2) / den as u64) as u128);
            let contribution = y * tw * uw;
            if product >= 0 {
                expected += contribution;
            } else {
                expected -= contribution;
            }
        }
    }
    assert_eq!(claim.value, expected.0);
    let mut changed = statement.remainder;
    changed[0] = add(changed[0], 1);
    assert!(verifier
        .verify_qkv(
            &QkvStatement {
                remainder: changed,
                ..statement
            },
            &result.proof
        )
        .is_err());
    assert!(verifier
        .verify_qkv(&statement, &result.proof[..result.proof.len() - 1])
        .is_err());
    let seed = [57; 32];
    let root = metal.prepare_akita_root(16, 47, seed).unwrap();
    let cpu = AkitaVerifier::new(16, 47, seed).unwrap();
    let start = Instant::now();
    let remainders = model.qkv_remainders(&trace, 0, 12).unwrap();
    assert_eq!(remainders.groups(), 2);
    assert!(remainders.commit(&root, 2).is_err());
    let groups: Vec<_> = (0..2)
        .map(|i| remainders.commit(&root, i).unwrap())
        .collect();
    let commitments: Vec<_> = groups.iter().map(CommittedRoot::payload).collect();
    let commit = start.elapsed();
    let start = Instant::now();
    let mut proof = remainders.prove_evaluations(&statement, &groups).unwrap();
    let open = start.elapsed();
    let start = Instant::now();
    cpu.verify_qkv_remainders(&statement, tokens.len(), &commitments, &proof)
        .unwrap();
    let verify_open = start.elapsed();
    let proof_size = proof.sumcheck.len()
        + proof
            .openings
            .iter()
            .map(|(values, bytes)| 16 * values.len() + bytes.len())
            .sum::<usize>();
    let bad_statement = QkvStatement {
        remainder: changed,
        ..statement
    };
    let false_claim = remainders
        .prove_evaluations(&bad_statement, &groups)
        .unwrap();
    let err = cpu
        .verify_qkv_remainders(&bad_statement, tokens.len(), &commitments, &false_claim)
        .err()
        .unwrap();
    assert_eq!(err.0, "QKV remainder terminal identity");
    assert!(cpu
        .verify_qkv_remainders(&statement, tokens.len(), &commitments[..1], &proof)
        .is_err());
    let mut swapped = commitments.clone();
    swapped.swap(0, 1);
    assert!(cpu
        .verify_qkv_remainders(&statement, tokens.len(), &swapped, &proof)
        .is_err());
    proof.openings[1].0[0] = add(proof.openings[1].0[0], 1);
    assert!(cpu
        .verify_qkv_remainders(&statement, tokens.len(), &commitments, &proof)
        .is_err());
    // A nonzero unused column cannot affect the three decoded remainders.
    // Its valid PCS opening must still fail the row-sum constraint.
    let mut addresses: Vec<_> = groups[0]
        .packed
        .read()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let unused = 46 * REMAINDER_ROWS;
    assert_eq!(addresses[unused], 16);
    addresses[unused] = 0;
    let bad_group = root.commit_resident(&addresses).unwrap();
    let bad_groups = [bad_group, remainders.commit(&root, 1).unwrap()];
    let roots = bad_groups.each_ref().map(CommittedRoot::payload);
    let bad_support = remainders
        .prove_evaluations(&statement, &bad_groups)
        .unwrap();
    let err = cpu
        .verify_qkv_remainders(&statement, tokens.len(), &roots, &bad_support)
        .err()
        .unwrap();
    assert_eq!(err.0, "QKV remainder terminal identity");
    eprintln!(
        "QKV remainder replay and commit {commit:?}, reduction and openings {open:?}, verify {verify_open:?}, {proof_size} bytes"
    );
    eprintln!(
        "QKV reduction {elapsed:?}, verify {verify:?}, {} bytes",
        result.proof.len()
    );
}

#[test]
fn greedy_dot_limits_cover_signed_rounding_and_ties() {
    for score in -3..=3 {
        let max = upper_logit(score);
        let min = -upper_logit(-score);
        assert_eq!(rounded_dot(signed_field(min).0).unwrap(), score);
        assert_eq!(rounded_dot(signed_field(max).0).unwrap(), score);
        assert_eq!(rounded_dot(signed_field(min - 1).0).unwrap(), score - 1);
        assert_eq!(rounded_dot(signed_field(max + 1).0).unwrap(), score + 1);
        assert_eq!(upper_logit(score - 1), min - 1);
    }
}

#[test]
#[ignore = "requires the pinned Qwen3-0.6B BF16 checkpoint"]
fn head_reduction_matches_normalized_row() {
    let path = std::env::var_os("QWEN3_CHECKPOINT").expect("set QWEN3_CHECKPOINT");
    let path = std::path::Path::new(&path);
    let metal = Metal::new().unwrap();
    let model = Qwen3::load(&metal, path).unwrap();
    let verifier = QwenVerifier::new(path).unwrap();
    let tokens = [151644, 8948, 198, 2610, 525, 264, 11190, 18328];
    let trace = model.trace(&tokens, &[7]).unwrap();
    let session = b"qwen3-output-reduction";
    let vocabulary = std::array::from_fn::<_, LOG_VOCAB, _>(|i| i as u128 + 3);

    let start = Instant::now();
    let reduction = model.reduce_head(&trace, 0, session, &vocabulary).unwrap();
    let prove = start.elapsed();
    let statement = HeadStatement {
        session,
        position: 7,
        winner: 198,
        vocabulary: &vocabulary,
        dot: reduction.dot,
        evaluation: reduction.evaluation,
    };
    let start = Instant::now();
    let claim = verifier.verify_head(&statement, &reduction.proof).unwrap();
    let verify = start.elapsed();
    assert_eq!(claim.input.channels, reduction.input.channels);
    assert_eq!(claim.input.value, reduction.input.value);
    let norm_statement = NormStatement {
        session,
        position: 7,
        layer: None,
        output: &claim.input,
        input_claim: None,
    };
    let start = Instant::now();
    let norm = model.reduce_final_norm(&trace, &norm_statement).unwrap();
    let prove_norm = start.elapsed();
    let start = Instant::now();
    let residual = verifier.verify_norm(&norm_statement, &norm).unwrap();
    let verify_norm = start.elapsed();
    let layer = trace.residuals[QWEN_LAYERS].read();
    let row = &layer[7 * QWEN_WIDTH..8 * QWEN_WIDTH];
    let expected_squares: u128 = row
        .iter()
        .map(|&x| i128::from(x as i32).unsigned_abs().pow(2))
        .sum();
    assert_eq!(expected_squares, norm.squares);
    let output_point: Vec<_> = residual.channels.iter().copied().map(VerifyField).collect();
    let evaluation = row
        .iter()
        .zip(verify_eq(&output_point))
        .fold(VerifyField(0), |value, (&x, w)| {
            value + signed_field(i64::from(x as i32)) * w
        });
    assert_eq!(evaluation.0, residual.value);
    let wrong_norm = NormReduction {
        squares: norm.squares + 1,
        remainder: norm.remainder,
        proof: norm.proof.clone(),
    };
    assert!(verifier.verify_norm(&norm_statement, &wrong_norm).is_err());
    let mut incoming = residual;
    let mut layer_prove = std::time::Duration::ZERO;
    let mut layer_verify = std::time::Duration::ZERO;
    let mut layer_bytes = 0;
    let mut mlp_verify = std::time::Duration::ZERO;
    let mut mlp_bytes = 0;
    let mut mlp_norm_verify = std::time::Duration::ZERO;
    let mut mlp_norm_bytes = 0;
    let mut attention_verify = std::time::Duration::ZERO;
    let mut attention_bytes = 0;
    let mut rotary_verify = std::time::Duration::ZERO;
    let mut rotary_bytes = 0;
    let mut replay_time = std::time::Duration::ZERO;
    let mut head_norm_verify = std::time::Duration::ZERO;
    let mut prefix_verify = Duration::ZERO;
    let mut head_norm_bytes = 0;
    let mut qkv_verify = std::time::Duration::ZERO;
    let mut qkv_bytes = 0;
    for index in (0..QWEN_LAYERS).rev() {
        let start = Instant::now();
        let replay = model.replay_layer(&trace, index, 7).unwrap();
        replay_time += start.elapsed();
        let s = LayerStatement {
            session,
            layer: index,
            position: 7,
            output: &incoming,
            branch: ResidualBranch::Mlp,
        };
        let start = Instant::now();
        let (
            mut proof,
            mut reduction,
            normalized,
            attention_projection,
            (mut attention, mut rotations, mut norms, qkv, norm),
        ) = model.reduce_layer(&replay, &s).unwrap();
        layer_prove += start.elapsed();
        let start = Instant::now();
        let verified = verifier.verify_layer(&s, &proof).unwrap();
        layer_verify += start.elapsed();
        layer_bytes += proof.proof.len() + 2 * 16;
        let mlp = MlpStatement {
            layer: index,
            position: 7,
            session,
            output: &verified.input,
        };
        let start = Instant::now();
        let claims = verifier.verify_mlp(&mlp, &reduction).unwrap();
        mlp_verify += start.elapsed();
        mlp_bytes += reduction.proof.len() + 16;
        let mlp_norm = NormStatement {
            session,
            position: 7,
            layer: Some(index),
            output: &claims.normalized,
            input_claim: Some(&verified.residual),
        };
        let start = Instant::now();
        let middle = verifier.verify_norm(&mlp_norm, &normalized).unwrap();
        mlp_norm_verify += start.elapsed();
        mlp_norm_bytes += normalized.proof.len() + 32;
        let pre_attention = LayerStatement {
            output: &middle,
            branch: ResidualBranch::Attention,
            ..s
        };
        let start = Instant::now();
        let after_attention = verifier
            .verify_layer(&pre_attention, &attention_projection)
            .unwrap();
        layer_verify += start.elapsed();
        layer_bytes += attention_projection.proof.len() + 32;
        let att = AttentionStatement {
            layer: index,
            position: 7,
            session,
            output: &after_attention.input,
        };
        let start = Instant::now();
        let attention_claims = verifier.verify_attention(&att, &attention).unwrap();
        attention_verify += start.elapsed();
        attention_bytes += attention.proof.len() + 17 * 16;
        let rotary = QkStatement {
            layer: index,
            position: 7,
            session,
            query: &attention_claims.query,
            key: &attention_claims.key,
        };
        let start = Instant::now();
        let [query, key] = verifier.verify_rope(&rotary, &rotations).unwrap();
        rotary_verify += start.elapsed();
        rotary_bytes += rotations
            .proof
            .iter()
            .map(|record| record.len() + 16)
            .sum::<usize>();
        let head_norm = QkStatement {
            layer: index,
            position: 7,
            session,
            query: &query,
            key: &key,
        };
        let start = Instant::now();
        let [raw_q, raw_k] = verifier.verify_head_norm(&head_norm, &norms).unwrap();
        head_norm_verify += start.elapsed();
        head_norm_bytes += norms.squares.iter().map(|row| 8 * row.len()).sum::<usize>()
            + norms.proof.iter().map(|p| p.len() + 16).sum::<usize>();
        let channels = |p: &ActivationClaim| {
            p.channels[..7]
                .iter()
                .chain(&p.channels[10..])
                .copied()
                .collect::<Vec<_>>()
        };
        let k = channels(&raw_k);
        let v = channels(&attention_claims.values);
        let token_points: [&[u128]; 3] = [
            &[1, 1, 1],
            &raw_k.channels[7..10],
            &attention_claims.values.channels[7..10],
        ];
        let channel_points: [&[u128]; 3] = [&raw_q.channels, &k, &v];
        let qkv_statement = QkvStatement {
            layer: index,
            position: 7,
            session,
            tokens: token_points,
            channels: channel_points,
            rounded: [raw_q.value, raw_k.value, attention_claims.values.value],
            remainder: qkv.remainder,
        };
        assert_eq!(qkv_statement.rounded, qkv.rounded);
        let start = Instant::now();
        let qkv_input = verifier.verify_qkv(&qkv_statement, &qkv.proof).unwrap();
        qkv_verify += start.elapsed();
        qkv_bytes += qkv.proof.len() + 48;
        let prefix = AttentionNormStatement {
            layer: index,
            position: 7,
            session,
            normalized: &qkv_input,
            residual: &after_attention.residual,
        };
        let started = Instant::now();
        let mixed = verifier.verify_attention_norm(&prefix, &norm).unwrap();
        prefix_verify += started.elapsed();
        if index == 0 {
            verifier.verify_embeddings(&tokens, &mixed).unwrap();
            let mut altered = tokens.to_vec();
            altered[0] = (altered[0] + 1) % QWEN_VOCAB as u32;
            assert!(verifier.verify_embeddings(&altered, &mixed).is_err());
            let wrong = ActivationClaim {
                channels: prefix.residual.channels.clone(),
                value: add(prefix.residual.value, 1),
            };
            assert!(verifier
                .verify_attention_norm(
                    &AttentionNormStatement {
                        residual: &wrong,
                        ..prefix
                    },
                    &norm
                )
                .is_err());
        }
        if index == QWEN_LAYERS - 1 {
            proof.residual = add(proof.residual, 1);
            assert!(verifier.verify_layer(&s, &proof).is_err());
            let scratch = &replay.work;
            let mid = &replay.mid;
            let [raw, mapped] = &replay.columns.mlp;
            let evaluate = |buffer: &Buffer, width: usize, claim: &ActivationClaim| {
                let words = buffer.read();
                let row = &words[..width];
                let point: Vec<_> = claim.channels.iter().copied().map(VerifyField).collect();
                let actual = row
                    .iter()
                    .zip(verify_eq(&point))
                    .fold(VerifyField(0), |sum, (&x, w)| {
                        sum + signed_field(i64::from(x as i32)) * w
                    });
                assert_eq!(actual.0, claim.value);
            };
            evaluate(&scratch.attention, 2048, &after_attention.input);
            evaluate(&scratch.gate, 3072, &verified.input);
            evaluate(mid, 1024, &verified.residual);
            evaluate(mid, 1024, &middle);
            let shared = ActivationClaim {
                channels: verified.residual.channels.clone(),
                value: add(verified.residual.value, 1),
            };
            let wrong = NormStatement {
                input_claim: Some(&shared),
                ..mlp_norm
            };
            assert!(verifier.verify_norm(&wrong, &normalized).is_err());
            let input = scratch.projection.hidden.read();
            let point = qkv_input
                .channels
                .iter()
                .copied()
                .map(VerifyField)
                .collect::<Vec<_>>();
            let expected = input
                .iter()
                .zip(verify_eq(&point))
                .fold(VerifyField(0), |sum, (&x, w)| {
                    sum + w * signed_field(i64::from(x as i32))
                });
            assert_eq!(expected.0, qkv_input.value);
            evaluate(&replay.columns.mlp_hidden, 1024, &claims.normalized);
            for (buffer, claim) in [(raw, &claims.gate), (mapped, &claims.silu)] {
                let point: Vec<_> = claim.channels.iter().copied().map(VerifyField).collect();
                let expected = buffer
                    .read()
                    .iter()
                    .zip(verify_eq(&point))
                    .fold(VerifyField(0), |sum, (&x, w)| {
                        sum + signed_field(i64::from(x as i32)) * w
                    });
                assert_eq!(expected.0, claim.value);
            }
            evaluate(&scratch.projection.q, 2048, &attention_claims.query);
            for (buffer, claim) in [
                (&scratch.projection.k, &attention_claims.key),
                (&scratch.v, &attention_claims.values),
            ] {
                let point: Vec<_> = claim.channels.iter().copied().map(VerifyField).collect();
                let eq = verify_eq(&point);
                let words = buffer.read();
                let actual = (0..8).fold(VerifyField(0), |sum, token| {
                    sum + (0..8).fold(VerifyField(0), |sub, head| {
                        sub + (0..128).fold(VerifyField(0), |row, channel| {
                            row + eq[(head * 8 + token) * 128 + channel]
                                * signed_field(i64::from(
                                    words[(token * 8 + head) * 128 + channel] as i32,
                                ))
                        })
                    })
                });
                assert_eq!(actual.0, claim.value);
            }
            let scores = scratch.scores.read();
            let table = model.exp.read();
            let point = attention_claims
                .exponential
                .channels
                .iter()
                .copied()
                .map(VerifyField)
                .collect::<Vec<_>>();
            let eq = verify_eq(&point);
            let mut exp = VerifyField(0);
            let mut score = VerifyField(0);
            for (head, &denominator) in attention.denominators.iter().enumerate() {
                let row = &scores[head * 8..(head + 1) * 8];
                let peak = row.iter().map(|&x| x as i32).max().unwrap();
                let mut sum = 0;
                for (key, &x) in row.iter().enumerate() {
                    let x = x as i32;
                    let id = ((peak - x + 32) / 64) as usize;
                    let weight = table.get(id).copied().unwrap_or(0);
                    sum += u128::from(weight);
                    exp += eq[head * 8 + key] * VerifyField(u128::from(weight));
                    score += eq[head * 8 + key] * signed_field(i64::from(x));
                }
                assert_eq!(sum, denominator);
            }
            assert_eq!(exp.0, attention_claims.exponential.value);
            assert_eq!(score.0, attention_claims.scores);
            let full = LayerBuffers::new(&metal, tokens.len(), false).unwrap();
            let full_mid = Buffer::new(&metal.device, tokens.len() * QWEN_WIDTH).unwrap();
            let full_after = Buffer::new(&metal.device, full_mid.words).unwrap();
            let batch = Batch::new(&metal).unwrap();
            full.record(
                &batch,
                &model,
                &model.layers[index],
                [&trace.residuals[index], &full_mid, &full_after],
                None,
            );
            batch.finish().unwrap();
            for (compact, rows, width) in [
                (&replay.mid, &full_mid, 1024),
                (&scratch.attention, &full.attention, 2048),
                (&scratch.gate, &full.gate, 3072),
                (&scratch.projection.q, &full.projection.q, 2048),
            ] {
                assert_eq!(compact.read(), rows.read()[7 * width..8 * width]);
            }
            assert_eq!(scores, full.scores.read()[(8 * 7) * 8..]);
            let earlier = full.attention.read();
            let earlier_row = &earlier[6 * 2048..7 * 2048];
            let earlier_eq = verify_eq(
                &after_attention
                    .input
                    .channels
                    .iter()
                    .copied()
                    .map(VerifyField)
                    .collect::<Vec<_>>(),
            );
            let earlier_value = earlier_row
                .iter()
                .zip(earlier_eq)
                .fold(VerifyField(0), |sum, (&x, w)| {
                    sum + signed_field(i64::from(x as i32)) * w
                });
            let earlier_claim = ActivationClaim {
                channels: after_attention.input.channels.clone(),
                value: earlier_value.0,
            };
            let earlier_statement = AttentionStatement {
                position: 6,
                output: &earlier_claim,
                ..att
            };
            let short = model.replay_layer(&trace, index, 6).unwrap();
            let earlier_skip = benchmark_row_claim(
                &trace.residuals[index],
                6,
                1024,
                after_attention.residual.channels.clone(),
            );
            let reductions = model
                .reduce_attention(&short, &earlier_statement, &earlier_skip)
                .unwrap();
            verify_attention_path(&verifier, &earlier_statement, &earlier_skip, &reductions);
            attention.denominators[0] += 1;
            assert!(verifier.verify_attention(&att, &attention).is_err());
            let q = replay.columns.rotary[0].read();
            let q_point: Vec<_> = query.channels.iter().copied().map(VerifyField).collect();
            let q_eval = q
                .iter()
                .zip(verify_eq(&q_point))
                .fold(VerifyField(0), |sum, (&x, w)| {
                    sum + signed_field(i64::from(x as i32)) * w
                });
            assert_eq!(q_eval.0, query.value);
            let k = replay.columns.rotary[1].read();
            let key_point: Vec<_> = key.channels.iter().copied().map(VerifyField).collect();
            let eq = verify_eq(&key_point);
            let mut actual = VerifyField(0);
            for token in 0..8 {
                for head in 0..8 {
                    for channel in 0..128 {
                        let original = k[(token * 8 + head) * 128 + channel] as i32;
                        actual += eq[(head * 8 + token) * 128 + channel]
                            * signed_field(i64::from(original));
                    }
                }
            }
            assert_eq!(actual.0, key.value);
            evaluate(&replay.columns.raw_qk[0], 2048, &raw_q);
            let proj = replay.columns.raw_qk[1].read();
            let point = raw_k
                .channels
                .iter()
                .copied()
                .map(VerifyField)
                .collect::<Vec<_>>();
            let eq = verify_eq(&point);
            let mut expected = VerifyField(0);
            for (group, sum) in norms.squares[1].iter().enumerate() {
                let token = group % 8;
                let head = group / 8;
                let row = &proj[(token * 8 + head) * 128..(token * 8 + head + 1) * 128];
                assert_eq!(
                    *sum,
                    row.iter()
                        .map(|&x| i64::from(x as i32).unsigned_abs().pow(2))
                        .sum::<u64>()
                );
                for (channel, &x) in row.iter().enumerate() {
                    expected += eq[group * 128 + channel] * signed_field(i64::from(x as i32));
                }
            }
            assert_eq!(expected.0, raw_k.value);
            norms.squares[1][0] += 1;
            assert!(verifier.verify_head_norm(&head_norm, &norms).is_err());
            rotations.remainder[1] = add(rotations.remainder[1], 1);
            assert!(verifier.verify_rope(&rotary, &rotations).is_err());
            reduction.remainder = add(reduction.remainder, 1);
            assert!(verifier.verify_mlp(&mlp, &reduction).is_err());
        }
        incoming = after_attention.residual;
    }
    eprintln!("prefix_norm_28_layers verify={prefix_verify:?}");
    verifier.verify_embedding(tokens[7], &incoming).unwrap();
    assert!(verifier.verify_embedding(tokens[6], &incoming).is_err());
    let total = replay_time + layer_prove;
    eprintln!("Qwen3 28-layer shared replay {replay_time:?}; replay and reductions {total:?}");
    eprintln!("Qwen3 28-layer QKV verifier {qkv_verify:?}, QKV {qkv_bytes} bytes");
    eprintln!("Qwen3 28-layer head RMS verify {head_norm_verify:?}, {head_norm_bytes} bytes");
    eprintln!("Qwen3 28-layer rotary verify {rotary_verify:?}, {rotary_bytes} bytes");
    eprintln!("Qwen3 28-layer Attention verify {attention_verify:?}, {attention_bytes} bytes");
    eprintln!("Qwen3 28-layer MLP norm fanout verify {mlp_norm_verify:?}, {mlp_norm_bytes} bytes");
    eprintln!("Qwen3 28-layer MLP branch verify {mlp_verify:?}, {mlp_bytes} bytes");
    eprintln!("Qwen3 28-layer selected-row layer reductions in one submission {layer_prove:?}, residual verify {layer_verify:?}, {layer_bytes} bytes");
    eprintln!(
        "Qwen3 final normalization reduction {prove_norm:?}, verify {verify_norm:?}, {} bytes",
        norm.proof.len()
    );

    let hidden = trace.head.read();
    let row = &hidden[7 * QWEN_WIDTH..8 * QWEN_WIDTH];
    let point = claim
        .input
        .channels
        .iter()
        .copied()
        .map(VerifyField)
        .collect::<Vec<_>>();
    let mut expected = VerifyField(0);
    for (&x, w) in row.iter().zip(verify_eq(&point)) {
        expected += signed_field(i64::from(x as i32)) * w;
    }
    assert_eq!(expected.0, claim.input.value);
    let mut expected_dot = 0i64;
    let mut score = 0i64;
    let mut total = VerifyField(0);
    let weights = verify_eq(&vocabulary.map(VerifyField));
    verifier
        .file
        .quantized(
            "model.embed_tokens.weight",
            &[QWEN_VOCAB, QWEN_WIDTH],
            |i, w| {
                let channel = i % QWEN_WIDTH;
                let token = i / QWEN_WIDTH;
                score += i64::from(row[channel] as i32) * i64::from(w);
                if channel == QWEN_WIDTH - 1 {
                    if token == 198 {
                        expected_dot = score;
                    }
                    let limit = upper_logit(claim.score - i64::from(token < 198));
                    assert!(limit >= score);
                    total += weights[token] * signed_field(limit - score);
                    score = 0;
                }
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(signed_field(expected_dot).0, reduction.dot);
    assert_eq!(total.0, claim.slack);
    assert!(verifier
        .verify_head(&statement, &reduction.proof[..320])
        .is_err());
    assert!(verifier
        .verify_head(
            &HeadStatement {
                winner: 199,
                ..statement
            },
            &reduction.proof
        )
        .is_err());
    eprintln!(
        "Qwen3 output reduction {prove:?}, verify {verify:?}, {} bytes",
        reduction.proof.len()
    );
}

#[test]
fn qkv_digit_packing_covers_every_biased_remainder() {
    let _pool = Pool::enter();
    let metal = Metal::new().unwrap();
    let mut source = Buffer::new(&metal.device, 16385).unwrap();
    source.upload(&(-8192i32..=8192).map(|x| x as u32).collect::<Vec<_>>());
    let packed = Buffer::new(&metal.device, 47 * REMAINDER_ROWS / 4).unwrap();
    let batch = Batch::new(&metal).unwrap();
    batch.dispatch(
        Kernel::pack_qkv_remainders,
        &[&source, &source, &source, &packed],
        [16385, 0, 0],
        packed.words.div_ceil(LANES),
        LANES,
    );
    batch.finish().unwrap();
    let bytes: Vec<_> = packed
        .read()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    for biased in 0..=16384 {
        let row = biased % REMAINDER_ROWS;
        let column = 4 * (biased / REMAINDER_ROWS);
        let digits = std::array::from_fn::<_, 4, _>(|i| {
            usize::from(bytes[(column + i) * REMAINDER_ROWS + row])
        });
        assert!(digits[..3].iter().all(|&d| d < 16) && digits[3] < 8);
        let value = digits[0]
            + 16 * digits[1]
            + 256 * digits[2]
            + 4096 * (digits[3] & 3)
            + (digits[3] >> 2);
        assert_eq!(value, biased);
    }
    assert_eq!(bytes[16 * REMAINDER_ROWS + 1], 16);
}

fn benchmark_row_claim(
    buffer: &Buffer,
    row: usize,
    width: usize,
    channels: Vec<u128>,
) -> ActivationClaim {
    let point = channels
        .iter()
        .copied()
        .map(VerifyField)
        .collect::<Vec<_>>();
    let words = buffer.read_prefix((row + 1) * width);
    let eval = words[row * width..]
        .iter()
        .zip(verify_eq(&point))
        .fold(VerifyField(0), |acc, (&w, r)| {
            acc + signed_field(i64::from(w as i32)) * r
        });
    ActivationClaim {
        channels,
        value: eval.0,
    }
}

fn verify_attention_path(
    v: &QwenVerifier,
    s: &AttentionStatement<'_>,
    skip: &ActivationClaim,
    (attention, rotate, heads, projection, prefix): &(
        AttentionReduction,
        RotaryReduction,
        HeadNormReduction,
        QkvReduction,
        PrefixNormReduction,
    ),
) -> ActivationClaim {
    let old = v.verify_attention(s, attention).unwrap();
    let rot = QkStatement {
        layer: s.layer,
        position: s.position,
        session: s.session,
        query: &old.query,
        key: &old.key,
    };
    let [q, k] = v.verify_rope(&rot, rotate).unwrap();
    let [q, k] = v
        .verify_head_norm(
            &QkStatement {
                query: &q,
                key: &k,
                ..rot
            },
            heads,
        )
        .unwrap();
    let bits = qkv_token_bits(s.position);
    let selected = (0..bits)
        .map(|b| u128::from((s.position >> b) & 1))
        .collect::<Vec<_>>();
    let parts = |p: &ActivationClaim| {
        p.channels[..7]
            .iter()
            .chain(&p.channels[7 + bits..])
            .copied()
            .collect::<Vec<_>>()
    };
    let kc = parts(&k);
    let vc = parts(&old.values);
    let input = v
        .verify_qkv(
            &QkvStatement {
                layer: s.layer,
                position: s.position,
                session: s.session,
                tokens: [
                    &selected,
                    &k.channels[7..7 + bits],
                    &old.values.channels[7..7 + bits],
                ],
                channels: [&q.channels, &kc, &vc],
                rounded: [q.value, k.value, old.values.value],
                remainder: projection.remainder,
            },
            &projection.proof,
        )
        .unwrap();
    v.verify_attention_norm(
        &AttentionNormStatement {
            layer: s.layer,
            position: s.position,
            session: s.session,
            normalized: &input,
            residual: skip,
        },
        prefix,
    )
    .unwrap()
}

#[test]
#[ignore = "requires QWEN3_CHECKPOINT and a 1024-token QWEN3_TOKENS file"]
fn benchmark_selected_row_layer() {
    let path = std::env::var_os("QWEN3_CHECKPOINT").unwrap();
    let tokens: Vec<u32> = std::fs::read_to_string(std::env::var_os("QWEN3_TOKENS").unwrap())
        .unwrap()
        .split_whitespace()
        .map(|w| w.parse().unwrap())
        .take(1024)
        .collect();
    assert_eq!(tokens.len(), 1024);
    let metal = Metal::new().unwrap();
    let model = Qwen3::load(&metal, std::path::Path::new(&path)).unwrap();
    let verifier = QwenVerifier::new(std::path::Path::new(&path)).unwrap();
    let start = Instant::now();
    let trace = model.trace(&tokens, &[1023]).unwrap();
    let forward = start.elapsed();
    let mut replay_time = Duration::ZERO;
    let mut prove = Duration::ZERO;
    let mut verify = Duration::ZERO;
    for layer in (0..QWEN_LAYERS).rev() {
        let start = Instant::now();
        let replay = model.replay_layer(&trace, layer, 1023).unwrap();
        replay_time += start.elapsed();
        let result = benchmark_row_claim(replay.after, 1023, 1024, (13..23).collect());
        let s = LayerStatement {
            layer,
            position: 1023,
            session: b"qwen3-selected-row",
            output: &result,
            branch: ResidualBranch::Mlp,
        };
        let start = Instant::now();
        let (down, mlp, norm, out, att) = model.reduce_layer(&replay, &s).unwrap();
        prove += start.elapsed();
        let start = Instant::now();
        let first = verifier.verify_layer(&s, &down).unwrap();
        let gated = verifier
            .verify_mlp(
                &MlpStatement {
                    layer,
                    position: 1023,
                    session: s.session,
                    output: &first.input,
                },
                &mlp,
            )
            .unwrap();
        let middle = verifier
            .verify_norm(
                &NormStatement {
                    layer: Some(layer),
                    position: 1023,
                    session: s.session,
                    output: &gated.normalized,
                    input_claim: Some(&first.residual),
                },
                &norm,
            )
            .unwrap();
        let projection = verifier
            .verify_layer(
                &LayerStatement {
                    output: &middle,
                    branch: ResidualBranch::Attention,
                    ..s
                },
                &out,
            )
            .unwrap();
        let input = verify_attention_path(
            &verifier,
            &AttentionStatement {
                layer,
                position: 1023,
                session: s.session,
                output: &projection.input,
            },
            &projection.residual,
            &att,
        );
        verify += start.elapsed();
        if layer == 0 {
            verifier.verify_embeddings(&tokens, &input).unwrap();
        }
    }
    eprintln!("1024 tokens, one query, 28 selected-row layer reductions: trace {forward:?}, replay {replay_time:?}, prove {prove:?}, verify {verify:?}");
}

#[test]
fn model_head_orders_signed_scores_and_breaks_rounded_ties_by_token() {
    let metal = Metal::new().unwrap();
    let upload = |words: &[u32]| {
        let mut b = Buffer::new(&metal.device, words.len()).unwrap();
        b.upload(words);
        b
    };
    let row = upload(&[1, 0, (-1i32) as u32, 0, 0, 0]);
    let ids = upload(&[0, 1, 2]);
    let mut weights = vec![0u32; 65];
    weights[3] = 8192;
    weights[35] = 8193;
    weights[64] = (-8192i16) as u16 as u32;
    let w = upload(&weights);
    let cand = Buffer::new(&metal.device, 3 * 3 * 3).unwrap();
    let out = Buffer::new(&metal.device, 3).unwrap();
    let batch = Batch::new(&metal).unwrap();
    batch.dispatch(
        Kernel::qwen_head,
        &[&row, &w, &cand, &ids],
        [2, 65, 3, 14],
        9,
        LANES,
    );
    batch.dispatch(
        Kernel::greedy_tokens,
        &[&row, &w, &cand, &out],
        [2, 65, 3, 14],
        3,
        LANES,
    );
    batch.finish().unwrap();
    assert_eq!(out.read(), [3, 64, 0]);
}
