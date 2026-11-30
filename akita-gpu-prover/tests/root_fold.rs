use super::*;

#[test]
fn sparse_root_response_and_packing_quotient_match_integer_reference() {
    let metal = Metal::new().unwrap();
    let key = metal.prepare_akita_root(13, 2, [5; 32]).unwrap();
    let mut addresses = vec![16; 1024];
    for (i, &v) in [(0, &1), (73, &7), (327, &0), (878, &15)].iter() {
        addresses[*i] = v;
    }
    let root = key.commit_resident(&addresses).unwrap();
    let opening = root.prepare_opening(&[2; 13]).unwrap();
    let coins: Vec<i16> = (0..16)
        .flat_map(|block| {
            (0..19).map(move |j| {
                let k = 1 + (j * 21 + block) % 512;
                if (block + j) % 3 == 0 {
                    -k
                } else {
                    k
                }
            })
        })
        .collect();
    let folded = opening.fold(&coins).unwrap();
    let (degree, positions, blocks, polynomials, depth) = (512, 2, 8, 2, 2);
    let width = degree * positions;
    let mut z = vec![0i32; 8 * width];
    let mut q = vec![0i32; degree];
    for poly in 0..polynomials {
        for block in 0..blocks {
            let ordinal = poly * blocks + block;
            for position in 0..positions {
                for a in 0..degree / 16 {
                    let addr =
                        addresses[(ordinal * positions + position) * degree / 16 + a] as usize;
                    if addr == 16 {
                        continue;
                    }
                    let coefficient = 16 * a + addr;
                    for coin in &coins[19 * ordinal..19 * (ordinal + 1)] {
                        let shift = coin.unsigned_abs() as usize - 1;
                        let degree_out = coefficient + shift;
                        let sign = i32::from(coin.signum());
                        z[block * width + position * degree + degree_out % degree] +=
                            if degree_out >= degree { -sign } else { sign };
                        if degree_out >= degree {
                            q[degree_out - degree] += sign * if position == 0 { -1 } else { 2 };
                        }
                    }
                }
            }
        }
    }
    let packed: Vec<_> = folded
        .response
        .read()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .map(|v| v as i8)
        .collect();
    for chunk in 0..8 {
        for position in 0..positions {
            for i in 0..degree {
                let first = ((chunk * positions + position) * depth) * degree + i;
                assert_eq!(
                    z[chunk * width + position * degree + i],
                    i32::from(packed[first]) + 8 * i32::from(packed[first + degree])
                );
            }
        }
    }
    for (actual, want) in folded.quotient.read().as_chunks::<4>().0.iter().zip(q) {
        let want = if want < 0 {
            MODULUS - (-want) as u128
        } else {
            want as u128
        };
        assert_eq!(scalar_from_words(actual), want);
    }
    assert!(opening.fold(&coins[1..]).is_err());

    // Both polynomials contribute 19 positives to one coefficient. The
    // scheduled two base-8 digits can encode at most 27 on the positive side.
    let mut addresses = vec![16; 1024];
    for i in 0..19 {
        let source = (511 - 16 * i) / 16;
        addresses[source] = 15;
        addresses[512 + source] = 15;
    }
    let root = key.commit_resident(&addresses).unwrap();
    let opening = root.prepare_opening(&[2; 13]).unwrap();
    let coins: Vec<_> = (0..16).flat_map(|_| (0..19).map(|i| 1 + 16 * i)).collect();
    assert!(opening
        .fold(&coins)
        .err()
        .unwrap()
        .to_string()
        .contains("digit depth"));
}

#[test]
fn native_akita_verifier_replays_gpu_root_fold_challenges() {
    use akita_challenges::{
        FoldChallengeDrawDomain, FoldChallengeFamily, OperatorNormRejection, SparseChallengeConfig,
    };
    use akita_config::proof_optimized::fp128::Field;
    use akita_params::{
        BlockGeometry, CommitmentSliceCount, GadgetDigits, GroupCommitPhaseParams,
        InnerCommitMatrixParams, OuterCommitMatrixParams, PolynomialGroupLayout, RoleParams,
        SisMatrixRole, SisModulusProfileId, SisTableDigest, SisTableKey,
        DEFAULT_SIS_SECURITY_POLICY,
    };
    use akita_transcript::{
        bind_instance, new_verifier_channel, public_bytes, public_fields, receive_field_group,
        receive_nonce, ProofChannel, ProtocolSiteId, VerifierTranscript,
    };
    use akita_types::proof::{Commitment, CommittedGroup, RingVec};
    let metal = Metal::new().unwrap();
    let to_field = |x| unsafe { Field::from_canonical_u128(x) };
    for (variables, polynomials, degree, blocks, terms, work) in
        [(13, 2, 512, 8, 19, 0), (16, 47, 128, 2, 31, 6)]
    {
        let key = metal
            .prepare_akita_root(variables, polynomials, [57; 32])
            .unwrap();
        let input: Vec<_> = (0..polynomials * (1 << (variables - 4)))
            .map(|i| if i % 29 == 0 { (i % 16) as u8 } else { 16 })
            .collect();
        let committed = key.commit_resident(&input).unwrap();
        let (columns, slices, outer_width, bound) = if degree == 512 {
            (2, 4, 688, 38_836)
        } else {
            (256, 2, 6063, 507_780)
        };
        let sis = |role, ring_dimension, coeff_linf_bound| SisTableKey {
            policy: DEFAULT_SIS_SECURITY_POLICY,
            table_digest: SisTableDigest::CURRENT,
            modulus_profile: SisModulusProfileId::Q128OffsetA7F7,
            role,
            ring_dimension,
            coeff_linf_bound,
        };
        let profile = GroupCommitPhaseParams {
            version: GroupCommitPhaseParams::VERSION,
            group: PolynomialGroupLayout::new(variables, polynomials),
            blocks: BlockGeometry::new(columns * blocks, columns, blocks),
            outer_slice_count: CommitmentSliceCount::try_new(slices).unwrap(),
            inner: RoleParams::new(
                GadgetDigits::new(3, 1),
                InnerCommitMatrixParams::try_new_with_min_rank(
                    sis(SisMatrixRole::Inner, degree as u32, bound),
                    columns,
                )
                .unwrap(),
            ),
            outer: RoleParams::new(
                GadgetDigits::new(3, 43),
                OuterCommitMatrixParams::try_new_with_min_rank(
                    sis(SisMatrixRole::Outer, 128, 7),
                    outer_width,
                )
                .unwrap(),
            ),
        };
        let native = CommittedGroup::new(
            profile,
            Commitment::new(RingVec::from_coeffs(
                committed
                    .payload
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(|&x| to_field(u128::from_le_bytes(x)))
                    .collect(),
            )),
        )
        .unwrap();
        assert_eq!(&committed.digest(), native.digest().as_bytes());
        let point: Vec<_> = (0..variables).map(|i| i as u128 + 7).collect();
        let open = committed.prepare_opening(&point).unwrap();
        let folded = open.fold_native(b"metal-fold-replay").unwrap();
        // Independently evaluate coefficients in the high half of the
        // unreduced products, including the identically zero last coefficient.
        let reference = akita_types::derive_public_matrix_prefix::<Field>(
            1 << 20,
            &akita_types::AkitaSetupSeed::shake256_paged_v1([57; 32]),
        );
        let key_words = reference.as_field_slice();
        let mut quotients = folded.relation_quotients.iter();
        for (chain, widths) in [
            (&committed.products, [128, 32, 16]),
            (&open.products, [128, 32, 16]),
        ] {
            for (product, n) in chain.iter().zip(widths) {
                let q = quotients.next().unwrap().read();
                let batches = product.image.words / (4 * n);
                let source = product.source.read();
                let columns = 4 * source.len() / (batches * n);
                for batch in 0..batches {
                    for index in [0, n / 2, n - 2, n - 1] {
                        let mut expected = to_field(0);
                        for column in 0..columns {
                            for j in index + 1..n {
                                let offset = (batch * columns + column) * n + j;
                                let d = ((source[offset / 4] >> ((offset % 4) * 8)) as u8) as i8;
                                let value = key_words[column * n + n + index - j];
                                expected += match d {
                                    0 => to_field(0),
                                    1 => value,
                                    -1 => to_field(0) - value,
                                    x => {
                                        value
                                            * to_field(if x < 0 {
                                                MODULUS - u128::from(x.unsigned_abs())
                                            } else {
                                                x as u128
                                            })
                                    }
                                };
                            }
                        }
                        let offset = 4 * (batch * n + index);
                        assert_eq!(
                            scalar_from_words(&q[offset..offset + 4]),
                            expected.to_canonical_u128()
                        );
                    }
                }
            }
        }
        assert!(quotients.next().is_none());
        check_successor(&committed, &open, &folded, profile, terms);
        let site = ProtocolSiteId::default();
        let mut verifier = new_verifier_channel(b"metal-fold-replay", &folded.proof);
        bind_instance(
            &mut verifier,
            &reference_descriptor(variables, polynomials, [57; 32]),
        )
        .unwrap();
        public_bytes(&mut verifier, site, native.digest().as_bytes()).unwrap();
        public_fields(
            &mut verifier,
            site,
            &point.iter().copied().map(to_field).collect::<Vec<_>>(),
        )
        .unwrap();
        public_fields(
            &mut verifier,
            site,
            &open
                .values
                .iter()
                .copied()
                .map(to_field)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let h = receive_field_group::<Field>(&mut verifier, site, 16).unwrap();
        assert_eq!(
            h.iter()
                .flat_map(|x| x.to_canonical_u128().to_le_bytes())
                .collect::<Vec<_>>(),
            open.payload
        );
        verifier.check_grind(polynomials.ilog2() + 1).unwrap();
        let weights = verifier.challenges::<Field>(polynomials).unwrap();
        assert_eq!(receive_nonce(&mut verifier).unwrap(), 0);
        if work != 0 {
            verifier.check_grind(work).unwrap();
        }
        let family = FoldChallengeFamily::new(
            FoldChallengeDrawDomain::SubringCoefficientPacking {
                challenge_subring_dimension: degree,
            },
            degree,
            SparseChallengeConfig::pm1_only(terms),
            None,
        )
        .unwrap();
        let stream = family.stream(blocks * polynomials).unwrap();
        let (bytes, coins) = verifier
            .challenge_message(stream.message_len(), |bytes| {
                let coins: Vec<_> = stream
                    .decode(bytes)?
                    .unwrap()
                    .iter()
                    .flat_map(|challenge| {
                        challenge
                            .positions
                            .iter()
                            .zip(challenge.coeffs.iter())
                            .map(|(&index, &sign)| (index as i16 + 1) * sign as i16)
                    })
                    .collect();
                Ok((bytes.to_vec(), coins))
            })
            .unwrap();
        let successor = receive_field_group::<Field>(&mut verifier, site, 16).unwrap();
        assert_eq!(
            successor
                .iter()
                .flat_map(|x| x.to_canonical_u128().to_le_bytes())
                .collect::<Vec<_>>(),
            folded.successor.payload()
        );
        let mut challenges = Vec::new();
        for (bits, count) in [
            (degree.ilog2() + 1, 1),
            (5, if degree == 512 { 20 } else { 22 }),
            (3, 4),
        ] {
            verifier.check_grind(bits).unwrap();
            challenges.extend(verifier.challenges::<Field>(count).unwrap());
        }
        assert_eq!(
            folded
                .ring_challenges
                .read()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| scalar_from_words(x))
                .collect::<Vec<_>>(),
            challenges
                .iter()
                .map(|x| x.to_canonical_u128())
                .collect::<Vec<_>>()
        );
        let rounds = folded
            .successor
            .live_coefficients()
            .next_power_of_two()
            .ilog2() as usize;
        let mut tau = challenges[1..=rounds].to_vec();
        tau.rotate_right(7);
        let mut point = Vec::with_capacity(rounds);
        let mut claim = to_field(0);
        for (round, &anchor) in tau.iter().enumerate() {
            let coeffs = receive_field_group::<Field>(&mut verifier, site, 4).unwrap();
            verifier.check_grind(3).unwrap();
            let r = verifier.challenges::<Field>(1).unwrap()[0];
            assert_eq!(
                r.to_canonical_u128(),
                scalar_from_words(&folded.range.rounds.read()[21 * round + 17..21 * round + 21]),
            );
            let q0 = claim - anchor * coeffs.iter().copied().fold(to_field(0), |a, b| a + b);
            let other = coeffs.iter().rev().fold(to_field(0), |a, &b| a * r + b);
            claim = q0 + r * other;
            point.push(r);
        }
        let image = receive_field_group::<Field>(&mut verifier, site, 1).unwrap()[0];
        let terminal = [0, 2, 6, 12]
            .into_iter()
            .fold(to_field(1), |a, k| a * (image - to_field(k)));
        assert_eq!(claim, terminal, "Stage 1 terminal claim");
        let equality = |point: &[Field]| {
            let mut w = vec![to_field(1)];
            for &r in point {
                let n = w.len();
                w.resize(2 * n, to_field(0));
                for i in 0..n {
                    let upper = w[i] * r;
                    w[i + n] = upper;
                    w[i] -= upper;
                }
            }
            w
        };
        let split = rounds / 2;
        let low = equality(&point[..split]);
        let high = equality(&point[split..]);
        let mut evaluation = to_field(0);
        for (j, words) in folded.successor.digits.read().into_iter().enumerate() {
            for (k, byte) in words.to_le_bytes().into_iter().enumerate() {
                let d = i32::from(byte as i8);
                if d != 0 && d != -1 {
                    let i = 4 * j + k;
                    evaluation += low[i & (low.len() - 1)]
                        * high[i >> split]
                        * to_field((d * (d + 1)) as u128);
                }
            }
        }
        assert_eq!(evaluation, image, "range image matches committed digits");
        let range_words = folded.range.terminal.read();
        let mut batching = [to_field(0); 2];
        for (index, slot) in batching.iter_mut().enumerate() {
            verifier.check_grind(1).unwrap();
            let r = verifier.challenges::<Field>(1).unwrap()[0];
            *slot = r;
            assert_eq!(
                r.to_canonical_u128(),
                scalar_from_words(&range_words[8 + 4 * index..12 + 4 * index])
            );
        }
        let alpha = challenges[0];
        let beta = equality(&challenges[rounds + 1..]);
        let last = committed.root.profile.inner.rows + committed.root.profile.slices + 6;
        let eval_payload = |alpha: Field, bytes: &[u8]| {
            bytes
                .as_chunks::<16>()
                .0
                .iter()
                .rev()
                .fold(to_field(0), |v, &b| {
                    v * alpha + to_field(u128::from_le_bytes(b))
                })
        };
        let scalar = weights
            .iter()
            .zip(&open.values)
            .fold(to_field(0), |a, (&b, &v)| a + b * to_field(v));
        let joint = batching[1] * image
            + beta[last - 1] * eval_payload(alpha, &open.payload)
            + beta[last - 2] * eval_payload(alpha, &committed.payload())
            + beta[last] * scalar;
        let replay_stage2 = |verifier: &mut akita_transcript::VerifierChannel<'_>,
                             proof: &FoldSumcheck,
                             successor: &SuccessorCommitment,
                             mut joint: Field,
                             oracle: &dyn Fn(&[Field]) -> (Field, Field)|
         -> (Vec<Field>, Field) {
            let mut next_point = Vec::with_capacity(proof.rounds.words / 17);
            let messages = proof.rounds.read();
            for round in 0..proof.rounds.words / 17 {
                let c = receive_field_group::<Field>(verifier, site, 3).unwrap();
                verifier.check_grind(2).unwrap();
                let r = verifier.challenges::<Field>(1).unwrap()[0];
                assert_eq!(
                    r.to_canonical_u128(),
                    scalar_from_words(&messages[17 * round + 13..17 * round + 17])
                );
                let linear = joint - c[0] - c[0] - c[1] - c[2];
                joint = c[0] + r * (linear + r * (c[1] + r * c[2]));
                next_point.push(r);
            }
            let w = receive_field_group::<Field>(verifier, site, 1).unwrap()[0];
            let low_point = equality(&next_point[..4]);
            let high_point = equality(&next_point[4..]);
            let (linear, quadratic) = oracle(&next_point);
            let want = w * linear + w * (w + to_field(1)) * quadratic;
            assert_eq!(joint, want, "Stage 2 combined output");
            let mut witness_eval = to_field(0);
            for (i, packed) in successor.digits.read().into_iter().enumerate() {
                for (k, byte) in packed.to_le_bytes().into_iter().enumerate() {
                    let j = 4 * i + k;
                    let d = byte as i8;
                    if d != 0 {
                        let val = to_field(u128::from(d.unsigned_abs()));
                        let v = low_point[j % 16] * high_point[j / 16] * val;
                        witness_eval = if d < 0 {
                            witness_eval - v
                        } else {
                            witness_eval + v
                        };
                    }
                }
            }
            assert_eq!(w, witness_eval, "Stage 2 successor opening value");
            (next_point, w)
        };
        let root_profile = &committed.root.profile;
        let root_range = RangeReplay {
            point,
            image,
            virtual_claim: to_field(0),
            eta: to_field(0),
            rho: batching[0],
            mix: batching[1],
        };
        let root_plan = LiftPlan {
            a: root_profile.inner,
            b: root_profile.outer,
            d: Matrix {
                rows: 1,
                columns: polynomials * blocks * degree * 43 / 128,
                degree: 128,
            },
            slices: root_profile.slices,
            polys: polynomials,
            retained: degree,
            basis: 3,
            depth: 43,
            fold_depth: if degree == 512 { 2 } else { 3 },
            chunk_ends: std::array::from_fn(|i| (i * blocks / 8) as u32),
            alignment: 32768,
        };
        let public_point: Vec<_> = open.point.iter().copied().map(to_field).collect();
        let root_c: Vec<Vec<_>> = coins
            .chunks(terms)
            .map(|r| {
                r.iter()
                    .map(|&c| ((c.unsigned_abs() - 1) as usize, c.signum() as i8))
                    .collect()
            })
            .collect();
        let oracle = |target: &[Field]| {
            lifted_oracle(
                &root_plan,
                key_words,
                &public_point,
                &challenges,
                &root_c,
                &weights,
                &root_range,
                target,
            )
        };
        let (next_point, w) = replay_stage2(
            &mut verifier,
            &folded.sumcheck,
            &folded.successor,
            joint,
            &oracle,
        );
        let (next, value) = folded.successor_evaluation();
        assert_eq!(
            next,
            next_point
                .into_iter()
                .map(|x| x.to_canonical_u128())
                .collect::<Vec<_>>()
        );
        assert_eq!(value, w.to_canonical_u128());
        let recursive = &folded.recursive;
        let profile = committed.root.profile.successor();
        public_fields(
            &mut verifier,
            site,
            &next.iter().copied().map(to_field).collect::<Vec<_>>(),
        )
        .unwrap();
        public_fields(&mut verifier, site, &[w]).unwrap();
        let payload = receive_field_group::<Field>(&mut verifier, site, 16).unwrap();
        assert_eq!(
            payload
                .iter()
                .flat_map(|x| x.to_canonical_u128().to_le_bytes())
                .collect::<Vec<_>>(),
            super::payload(&recursive.products[2].image)
        );
        assert!(receive_nonce(&mut verifier).unwrap() < 4096);
        verifier
            .check_grind(profile.blocks.next_power_of_two().ilog2())
            .unwrap();
        let family = FoldChallengeFamily::new(
            FoldChallengeDrawDomain::SubringCoefficientPacking {
                challenge_subring_dimension: 64,
            },
            64,
            SparseChallengeConfig {
                count_pm1: 31,
                count_pm2: 10,
            },
            None,
        )
        .unwrap();
        let stream = family.stream(profile.blocks).unwrap();
        let (message, supports) = verifier
            .challenge_message(stream.message_len(), |bytes| {
                Ok((bytes.to_vec(), stream.decode(bytes)?.unwrap()))
            })
            .unwrap();
        let committed_challenges = recursive.duplex.read();
        assert_eq!(
            committed_challenges[..message.len() / 4]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
            message
        );
        let compact: Vec<_> = supports
            .iter()
            .flat_map(|s| {
                s.positions.iter().zip(s.coeffs.iter()).map(|(&p, &v)| {
                    let magnitude = 1 + p + 64 * u32::from(v.unsigned_abs() - 1);
                    (v.signum() as i32 * magnitude as i32) as u32
                })
            })
            .collect();
        assert_eq!(recursive.coins.read(), compact);
        compare_recursive_response(&folded, &profile, &compact, &next);
        let next_payload = receive_field_group::<Field>(&mut verifier, site, 16).unwrap();
        assert_eq!(
            next_payload
                .iter()
                .flat_map(|x| x.to_canonical_u128().to_le_bytes())
                .collect::<Vec<_>>(),
            recursive.successor.payload()
        );
        let next_rounds = recursive.successor.live.next_power_of_two().ilog2() as usize;
        let mut ring_switch = Vec::new();
        for (work, count) in [
            (profile.inner.degree.ilog2() + 1, 1),
            (5, next_rounds),
            (3, 4),
        ] {
            verifier.check_grind(work).unwrap();
            ring_switch.extend(verifier.challenges::<Field>(count).unwrap());
        }
        assert_eq!(
            recursive
                .ring_challenges
                .read()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| scalar_from_words(w))
                .collect::<Vec<_>>(),
            ring_switch
                .iter()
                .map(|x| x.to_canonical_u128())
                .collect::<Vec<_>>()
        );
        let replay_range = |verifier: &mut akita_transcript::VerifierChannel<'_>,
                            range: &RangeProof,
                            challenges: &[Field],
                            successor: &SuccessorCommitment,
                            log_basis: u32,
                            geometry: Option<(usize, u64)>|
         -> RangeReplay {
            let plan = akita_params::DigitRangePlan::new(1 << log_basis).unwrap();
            let mut anchor = challenges[1..range.rounds.words / 21 + 1].to_vec();
            anchor.rotate_right(6);
            let mut claim = to_field(0);
            let mut batch = vec![to_field(1)];
            let replay_rounds = |stream: &mut akita_transcript::VerifierChannel<'_>,
                                 anchor: &[Field],
                                 degree: usize,
                                 initial: Field,
                                 records: &Buffer|
             -> (Vec<Field>, Field) {
                let mut result = initial;
                let mut point = Vec::with_capacity(anchor.len());
                let records = records.read();
                for (j, &anchor) in anchor.iter().enumerate() {
                    let coefficients = receive_field_group::<Field>(stream, site, degree).unwrap();
                    stream.check_grind(if degree == 2 { 2 } else { 3 }).unwrap();
                    let r = stream.challenges::<Field>(1).unwrap()[0];
                    assert_eq!(
                        r.to_canonical_u128(),
                        scalar_from_words(&records[21 * j + 17..21 * j + 21])
                    );
                    let sum = coefficients.iter().copied().fold(to_field(0), |a, b| a + b);
                    let value = coefficients
                        .iter()
                        .rev()
                        .fold(to_field(0), |a, &b| a * r + b);
                    result = result - anchor * sum + r * value;
                    point.push(r);
                }
                (point, result)
            };
            for (&degree, record) in plan.product_stage_arities().iter().zip(&range.products) {
                let bad = successor
                    .digits
                    .read()
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .map(|x| x as i8)
                    .enumerate()
                    .find(|&(_, x)| !(-32..32).contains(&x));
                assert_eq!(bad, None, "live {}", successor.live);
                let (point, expected) =
                    replay_rounds(verifier, &anchor, degree, claim, &record.rounds);
                let values = receive_field_group::<Field>(verifier, site, record.children).unwrap();
                let want = batch.iter().zip(values.chunks_exact(degree)).fold(
                    to_field(0),
                    |a, (&w, values)| {
                        a + w * values.iter().copied().fold(to_field(1), |a, b| a * b)
                    },
                );
                assert_eq!(
                    expected, want,
                    "recursive range product, live {}, degree {degree}",
                    successor.live
                );
                verifier
                    .check_grind(if degree == 2 { 1 } else { 3 })
                    .unwrap();
                let gamma = verifier.challenges::<Field>(1).unwrap()[0];
                batch = plan.interstage_batch_weights(gamma, values.len());
                claim = plan.batch_claims(&batch, &values).unwrap();
                anchor = point;
            }
            let coefficients = plan
                .batch_leaf_polynomials(&batch, &plan.leaf_coeffs())
                .unwrap();
            let mut virtual_claim = to_field(0);
            let mut eta = to_field(0);
            let (range_point, image) = if let Some((positions, cap)) = geometry {
                let mut norm = [0u128];
                verifier.exchange(&mut norm).unwrap();
                assert!(norm[0] <= cap as u128);
                verifier.check_grind(1).unwrap();
                let merge = verifier.challenges::<Field>(1).unwrap()[0];
                claim += merge * to_field(norm[0]);
                let mut query = Vec::new();
                let point_words = range.rounds.read();
                for record in point_words.as_chunks::<21>().0 {
                    let c = receive_field_group::<Field>(verifier, site, 5).unwrap();
                    verifier.check_grind(3).unwrap();
                    let r = verifier.challenges::<Field>(1).unwrap()[0];
                    assert_eq!(r.to_canonical_u128(), scalar_from_words(&record[17..]));
                    let linear = claim
                        - c[0]
                        - c[0]
                        - c[1..].iter().copied().fold(to_field(0), |a, b| a + b);
                    claim = c[0]
                        + r * (linear
                            + r * c[1..].iter().rev().fold(to_field(0), |a, &b| a * r + b));
                    query.push(r);
                }
                let z = receive_field_group::<Field>(verifier, site, 1).unwrap()[0];
                let image = receive_field_group::<Field>(verifier, site, 1).unwrap()[0];
                let eq = anchor.iter().zip(&query).fold(to_field(1), |eq, (&a, &r)| {
                    eq * ((to_field(1) - a) * (to_field(1) - r) + a * r)
                });
                assert_eq!(
                    claim,
                    eq * plan.evaluate_leaf_polynomial(&coefficients, image) + merge * z * z
                );
                let lo = equality(&query[..6]);
                let hi = equality(&query[6..]);
                let digits: Vec<_> = successor
                    .digits
                    .read()
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .map(|x| x as i8)
                    .collect();
                let mut computed = to_field(0);
                let mut squared = 0u128;
                for (column, &high) in hi.iter().take(positions).enumerate() {
                    for (k, &low) in lo.iter().enumerate() {
                        let address = 128 * column + k;
                        let v = i32::from(digits[address])
                            + (i32::from(digits[address + 64]) << log_basis);
                        squared += u128::from(v.unsigned_abs()).pow(2);
                        let val = if v < 0 {
                            to_field(MODULUS - v.unsigned_abs() as u128)
                        } else {
                            to_field(v as u128)
                        };
                        computed += high * low * val;
                    }
                }
                assert_eq!(squared, norm[0]);
                assert_eq!(computed, z);
                verifier.check_grind(1).unwrap();
                eta = verifier.challenges::<Field>(1).unwrap()[0];
                virtual_claim = eta * z;
                (query, image)
            } else {
                let (range_point, residual) =
                    replay_rounds(verifier, &anchor, 4, claim, &range.rounds);
                let image = receive_field_group::<Field>(verifier, site, 1).unwrap()[0];
                assert_eq!(
                    residual,
                    plan.evaluate_leaf_polynomial(&coefficients, image)
                );
                (range_point, image)
            };
            let low = equality(&range_point[..8]);
            let high = equality(&range_point[8..]);
            let mut direct = to_field(0);
            for (i, word) in successor.digits.read().into_iter().enumerate() {
                for (k, byte) in word.to_le_bytes().into_iter().enumerate() {
                    let d = i32::from(byte as i8);
                    if d != 0 && d != -1 {
                        let addr = 4 * i + k;
                        direct +=
                            low[addr % 256] * high[addr / 256] * to_field((d * (d + 1)) as u128);
                    }
                }
            }
            assert_eq!(direct, image, "recursive range image");
            let rho = if range.compressed {
                verifier.check_grind(1).unwrap();
                verifier.challenges::<Field>(1).unwrap()[0]
            } else {
                to_field(0)
            };
            verifier.check_grind(1).unwrap();
            let mix = verifier.challenges::<Field>(1).unwrap()[0];
            RangeReplay {
                point: range_point,
                image,
                virtual_claim,
                eta,
                rho,
                mix,
            }
        };
        let stage1 = replay_range(
            &mut verifier,
            &recursive.range,
            &ring_switch,
            &recursive.successor,
            profile.log_basis,
            None,
        );
        let n = profile.inner.rows + profile.slices + profile.opening.rows + 5;
        let beta = equality(&ring_switch[next_rounds + 1..]);
        let alpha = ring_switch[0];
        let joint = stage1.mix * stage1.image
            + beta[n - 1] * eval_payload(alpha, &super::payload(&recursive.products[2].image))
            + beta[n - 2] * eval_payload(alpha, folded.successor.payload())
            + beta[n] * w;
        let recursive_plan = LiftPlan {
            a: profile.inner,
            b: profile.outer,
            d: profile.opening,
            slices: profile.slices,
            polys: 1,
            retained: 64,
            basis: profile.log_basis,
            depth: profile.depth as usize,
            fold_depth: profile.response_depth as usize,
            chunk_ends: profile.chunks,
            alignment: 65536,
        };
        let recursive_coins: Vec<Vec<_>> = supports
            .iter()
            .map(|c| {
                c.positions
                    .iter()
                    .copied()
                    .map(|p| p as usize)
                    .zip(c.coeffs.iter().copied())
                    .collect()
            })
            .collect();
        let public_point: Vec<_> = next.iter().copied().map(to_field).collect();
        let oracle = |target: &[Field]| {
            lifted_oracle(
                &recursive_plan,
                key_words,
                &public_point,
                &ring_switch,
                &recursive_coins,
                &[to_field(1)],
                &stage1,
                target,
            )
        };
        let (point, evaluation) = replay_stage2(
            &mut verifier,
            &recursive.sumcheck,
            &recursive.successor,
            joint,
            &oracle,
        );
        let plans = std::iter::once(committed.root.profile.reduced())
            .chain(ReducedStep::suffix(polynomials))
            .chain([ReducedStep::final_nonterminal(polynomials)]);
        let mut incoming = &recursive.successor;
        let mut terminal_commitment = None;
        let (mut point, mut evaluation) = (point, evaluation);
        for (reduced, plan) in std::iter::once(&folded.reduced)
            .chain(&folded.suffix)
            .zip(plans)
        {
            public_fields(&mut verifier, site, &point).unwrap();
            public_fields(&mut verifier, site, &[evaluation]).unwrap();
            let h =
                receive_field_group::<Field>(&mut verifier, site, reduced.h.len() / 16).unwrap();
            assert_eq!(
                h.iter()
                    .flat_map(|f| f.to_canonical_u128().to_le_bytes())
                    .collect::<Vec<_>>(),
                reduced.opening_payload()
            );
            assert!(receive_nonce(&mut verifier).unwrap() < 4096);
            verifier
                .check_grind(plan.blocks.next_power_of_two().ilog2())
                .unwrap();
            let family = FoldChallengeFamily::new(
                FoldChallengeDrawDomain::EvaluationTrace,
                64,
                SparseChallengeConfig {
                    count_pm1: 31,
                    count_pm2: if plan.norm_cap.is_some() { 11 } else { 10 },
                },
                plan.norm_cap
                    .map(|_| OperatorNormRejection::D64_SELECTIVE_L2),
            )
            .unwrap();
            let stream = family.stream(plan.blocks).unwrap();
            let (message, coins) = verifier
                .challenge_message(stream.message_len(), |bytes| {
                    Ok((bytes.to_vec(), stream.decode(bytes)?.unwrap()))
                })
                .unwrap();
            assert_eq!(
                reduced.duplex.read()[..message.len() / 4]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
                message
            );
            let outgoing = receive_field_group::<Field>(
                &mut verifier,
                site,
                reduced.successor.payload().len() / 16
                    - if reduced.successor.terminal.is_some() {
                        2
                    } else {
                        0
                    },
            )
            .unwrap();
            let mut binding: Vec<_> = outgoing
                .iter()
                .flat_map(|f| f.to_canonical_u128().to_le_bytes())
                .collect();
            if reduced.successor.terminal.is_some() {
                let digest = akita_transcript::receive_field_digest(&mut verifier, site).unwrap();
                binding.extend(digest);
                terminal_commitment = Some((outgoing, digest));
            }
            assert_eq!(binding, reduced.successor.payload());
            let width = reduced.successor.live.next_power_of_two().ilog2() as usize;
            let row_count = plan.opening_rows();
            let row_bits = row_count.next_power_of_two().ilog2() as usize;
            let mut sw = Vec::new();
            for (work, count) in [
                (7, 1),
                (width.ilog2() + 1, width),
                (row_bits.ilog2() + 1, row_bits),
            ] {
                verifier.check_grind(work).unwrap();
                sw.extend(verifier.challenges::<Field>(count).unwrap());
            }
            assert_eq!(
                reduced
                    .challenges
                    .read()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| scalar_from_words(x))
                    .collect::<Vec<_>>(),
                sw.iter().map(|f| f.to_canonical_u128()).collect::<Vec<_>>()
            );
            let stage1 = replay_range(
                &mut verifier,
                &reduced.range,
                &sw,
                &reduced.successor,
                plan.basis,
                plan.norm_cap.map(|cap| (plan.positions, cap)),
            );
            let beta = equality(&sw[width + 1..]);
            let alpha = sw[0];
            let n = row_count - 1;
            let bound = if plan.compression.is_some() {
                beta[n - 2] * eval_payload(alpha, incoming.payload())
            } else {
                incoming
                    .payload()
                    .as_chunks::<1024>()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(row, bytes)| beta[1 + plan.rank_a + row] * eval_payload(alpha, bytes))
                    .fold(to_field(0), |sum, value| sum + value)
            };
            let joint = stage1.virtual_claim
                + stage1.mix * stage1.image
                + beta[n - 1] * eval_payload(alpha, &reduced.h)
                + bound
                + beta[n] * evaluation;
            let oracle = |target: &[Field]| {
                reduced_oracle(&plan, key_words, &point, &sw, &coins, &stage1, target)
            };
            (point, evaluation) = replay_stage2(
                &mut verifier,
                &reduced.sumcheck,
                &reduced.successor,
                joint,
                &oracle,
            );
            incoming = &reduced.successor;
        }
        let (t, t_last) = terminal_commitment.unwrap();
        check_terminal(&mut verifier, &point, evaluation, &t, t_last, key_words);
        verifier.check_eof().unwrap();
        check_second_layout(&folded, &profile, rounds);
        let gpu_words = folded.duplex.read();
        assert_eq!(
            gpu_words[..bytes.len() / 4]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
            bytes
        );
        assert_eq!(
            folded
                .weights
                .read()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| scalar_from_words(x))
                .collect::<Vec<_>>(),
            weights
                .iter()
                .map(|x| x.to_canonical_u128())
                .collect::<Vec<_>>()
        );
        let rank_count = committed.inner.words / (4 * polynomials * blocks * degree);
        let depth = if degree == 512 { 2 } else { 3 };
        let response = folded.witness.response.read();
        let coefficient = |column, j| -> i32 {
            (0..8)
                .flat_map(|c| (0..depth).map(move |k| (c, k)))
                .map(|(chunk, k)| {
                    let byte = ((chunk * columns + column) * depth + k) * degree + j;
                    let digit = ((response[byte / 4] >> (8 * (byte % 4))) as u8) as i8;
                    i32::from(digit) << (3 * k)
                })
                .sum()
        };
        let images = committed.inner.read();
        let q = folded.inner_quotient.read();
        for row in 0..rank_count {
            for index in [0, degree / 2, degree - 2, degree - 1] {
                let mut expected = to_field(0);
                for (block, round) in coins.chunks_exact(terms).enumerate() {
                    for &coin in round {
                        let shift = usize::from(coin.unsigned_abs()) - 1;
                        if shift > index {
                            let k = (block * rank_count + row) * degree + degree + index - shift;
                            let t = to_field(scalar_from_words(&images[4 * k..4 * k + 4]));
                            expected = if coin > 0 { expected + t } else { expected - t };
                        }
                    }
                }
                for column in 0..columns {
                    for j in index + 1..degree {
                        let d = coefficient(column, j);
                        let scaled = key_words
                            [(row * columns + column) * degree + degree + index - j]
                            * to_field(u128::from(d.unsigned_abs()));
                        expected = if d < 0 {
                            expected + scaled
                        } else {
                            expected - scaled
                        };
                    }
                }
                let k = 4 * (row * degree + index);
                assert_eq!(
                    scalar_from_words(&q[k..k + 4]),
                    expected.to_canonical_u128()
                );
            }
        }
        let reference = open.fold(&coins).unwrap();
        assert_eq!(folded.witness.response.read(), reference.response.read());
        assert_eq!(folded.witness.quotient.read(), reference.quotient.read());
    }
}

fn check_successor(
    root: &CommittedRoot<'_, '_>,
    open: &OpeningPreparation<'_, '_, '_>,
    fold: &NativeRootFold,
    profile: akita_params::GroupCommitPhaseParams,
    terms: usize,
) {
    use akita_challenges::SparseChallengeConfig;
    use akita_config::proof_optimized::fp128::Field;
    use akita_params::{
        ChunkedWitnessCfg, CommitmentPayloadMode, CommittedGroupParams, CommittedSourceEncoding,
        GroupOpenPhaseParams, GroupOpeningPlan, OpenCommitMatrixParams, OpeningClaimsLayout,
        OpeningMethod, RelationQuotientPlan, RelationWitnessGeometry, RingRelationMode,
        SisMatrixRole, WitnessLayout,
    };
    let p = &root.root.profile;
    let degree = p.inner.degree;
    let mut d_key = profile.outer.matrix.sis_table_key();
    d_key.role = SisMatrixRole::Open;
    let d = OpenCommitMatrixParams::try_new_with_min_rank(
        d_key,
        p.polynomials * p.blocks * degree * 43 / 128,
    )
    .unwrap();
    let mut params = CommittedGroupParams::try_new(
        vec![GroupOpenPhaseParams {
            profile,
            opening: GroupOpeningPlan {
                opening_method: OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension: degree,
                },
                fold_challenge_config: SparseChallengeConfig::pm1_only(terms),
                log_basis_open: 3,
                num_digits_open: 43,
                num_digits_fold: if degree == 512 { 2 } else { 3 },
            },
            setup_natural_len: None,
        }],
        d,
        CommitmentPayloadMode::Compressed,
        RingRelationMode::QuotientLift,
        CommittedSourceEncoding::CanonicalCoefficientTable,
        ChunkedWitnessCfg {
            num_chunks: 8,
            num_activated_levels: 2,
        },
    )
    .unwrap();
    params.successor_block_len = Some(32768);
    let claims = OpeningClaimsLayout::new(p.values.ilog2() as usize, p.polynomials).unwrap();
    let geometry = RelationWitnessGeometry::for_level(&params, &claims, 1).unwrap();
    let layout = WitnessLayout::new(
        &params,
        &claims,
        &geometry,
        8,
        RelationQuotientPlan::for_field_bits(&params, 128).unwrap(),
    )
    .unwrap();
    let successor = &fold.successor;
    let next = p.successor();
    let witness = check_layout(
        &layout,
        successor,
        WitnessDigits {
            z: &fold.witness.response,
            packing: &fold.witness.quotient,
            a: &fold.inner_quotient,
            quotients: &fold.relation_quotients,
            commit: &root.products,
            open: &open.products,
            chunks: std::array::from_fn(|i| (i * p.blocks / 8) as u32),
            polynomials: p.polynomials,
            a_rows: p.inner.rows,
            a_degree: degree,
            b_degree: 128,
            d_degree: 128,
            b_slices: p.slices,
            retained: degree,
            depth: 43,
            basis: 3,
            alignment: 32768,
        },
    );
    let bytes = |buffer: &Buffer| -> Vec<i8> {
        buffer
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .map(|v| v as i8)
            .collect()
    };
    let unpack = |b: &Buffer| -> Vec<u128> {
        b.read()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| scalar_from_words(w))
            .collect()
    };
    let balanced = |n: u128, bits: u32, depth: usize| {
        let base = 1i128 << bits;
        let mut n = if n > MODULUS / 2 {
            -((MODULUS - n) as i128)
        } else {
            n as i128
        };
        (0..depth).map(move |_| {
            let d = (n + base / 2).rem_euclid(base) - base / 2;
            n = (n - d) / base;
            d as i8
        })
    };
    let key = akita_types::derive_public_matrix_prefix::<Field>(
        next.inner.len().max(next.outer.len()),
        &akita_types::AkitaSetupSeed::shake256_paged_v1([57; 32]),
    );
    let key = key.as_field_slice();
    let to_field = |x| unsafe { Field::from_canonical_u128(x) };
    let product = |position: usize, ring: usize, digits: &[i8], key: &[Field]| {
        let mut value = to_field(0);
        for (digits, key) in digits.chunks_exact(ring).zip(key.chunks_exact(ring)) {
            for (j, &d) in digits.iter().enumerate() {
                if d != 0 {
                    let t =
                        key[(ring + position - j) % ring] * to_field(u128::from(d.unsigned_abs()));
                    value = if (d < 0) != (j > position) {
                        value - t
                    } else {
                        value + t
                    };
                }
            }
        }
        value
    };
    let inner = unpack(&successor.inner);
    let w = next.inner.columns * next.inner.degree;
    for block in [0, next.blocks / 2, next.blocks - 1] {
        for row in 0..next.inner.rows {
            let coeff = (13 * row + 7) % next.inner.degree;
            assert_eq!(
                inner[(block * next.inner.rows + row) * next.inner.degree + coeff],
                product(
                    coeff,
                    next.inner.degree,
                    &witness[block * w..(block + 1) * w],
                    &key[row * w..]
                )
                .to_canonical_u128(),
            );
        }
    }
    let outer = &successor.products[0];
    let actual = bytes(&outer.source);
    let mut expected = vec![0i8; actual.len()];
    for (i, &x) in inner.iter().enumerate() {
        let n = next.outer.degree;
        let base = (i / n) * n * next.depth as usize + i % n;
        for (j, d) in balanced(x, next.log_basis, next.depth as usize).enumerate() {
            expected[base + j * n] = d;
        }
    }
    assert!(actual == expected, "successor outer digits differ");
    let per_slice = next.outer.len();
    let outer_values = unpack(&outer.image);
    for slice in 0..next.slices {
        for coeff in [0, next.outer.degree - 1] {
            let d = &actual[slice * per_slice..(slice + 1) * per_slice];
            assert_eq!(
                outer_values[slice * next.outer.degree + coeff],
                product(coeff, next.outer.degree, d, key).to_canonical_u128(),
            );
        }
    }
    let mut packed = outer_values;
    for degree in [32, 16] {
        let digits: Vec<_> = (0..128)
            .flat_map(|bit| {
                packed.iter().map(move |&x| {
                    let neg = if x == 0 { 0 } else { MODULUS - x };
                    -(((neg >> bit) & 1) as i8)
                })
            })
            .collect();
        packed = (0..degree)
            .map(|k| product(k, degree, &digits, key).to_canonical_u128())
            .collect();
    }
    assert_eq!(
        successor.payload(),
        packed
            .into_iter()
            .flat_map(u128::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

fn compare_recursive_response(
    fold: &NativeRootFold,
    p: &SuccessorProfile,
    compact: &[u32],
    point: &[u128],
) {
    use akita_config::proof_optimized::fp128::Field;
    let field = |x| unsafe { Field::from_canonical_u128(x) };
    let signed = |d: i32| {
        let x = field(u128::from(d.unsigned_abs()));
        if d < 0 {
            field(0) - x
        } else {
            x
        }
    };
    let unpack = |b: &Buffer| -> Vec<i8> {
        b.read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .map(|x| x as i8)
            .collect()
    };
    let digits = unpack(&fold.successor.digits);
    let z = unpack(&fold.recursive.response);
    let inner = fold.successor.inner.read();
    let q_a = fold.recursive.inner_quotient.read();
    let n = p.inner.degree;
    let embedding = n / 64;
    let columns = p.inner.columns;
    let depth = p.response_depth as usize;
    let eq = |first: usize, len: usize, i: usize| {
        (0..len).fold(field(1), |v, bit| {
            let r = field(point[first + bit]);
            v * if i >> bit & 1 == 0 { field(1) - r } else { r }
        })
    };
    let part = fold.recursive.partials.read();
    for block in [0, p.blocks / 2, p.blocks - 1] {
        for coefficient in [0, 13, 63] {
            let mut want = field(0);
            for pos in 0..columns {
                for low in 0..embedding {
                    let i = (block * columns + pos) * n + coefficient * embedding + low;
                    want += signed(i32::from(digits[i]))
                        * eq(n.ilog2() as usize, columns.ilog2() as usize, pos)
                        * eq(0, embedding.ilog2() as usize, low);
                }
            }
            let i = (block * 64 + coefficient) * 4;
            assert_eq!(scalar_from_words(&part[i..i + 4]), want.to_canonical_u128());
        }
    }
    let actual = |chunk, col, k| -> i32 {
        (0..depth)
            .map(|digit| {
                let at = ((chunk * columns + col) * depth + digit) * n + k;
                i32::from(z[at]) << (p.log_basis as usize * digit)
            })
            .sum()
    };
    for chunk in 0..8 {
        for col in [0, columns / 2, columns - 1] {
            for k in [0, 17, n - 1] {
                let mut expected = 0;
                for block in p.chunks[chunk] as usize..p.chunks[chunk + 1] as usize {
                    for coin in &compact[block * 41..(block + 1) * 41] {
                        let c = *coin as i32;
                        let code = (c.unsigned_abs() - 1) as usize;
                        let shift = (code % 64) * embedding;
                        let mag = (1 + code / 64) as i32;
                        let j = (n + k - shift) % n;
                        let d = digits[(block * columns + col) * n + j];
                        expected +=
                            i32::from(d) * c.signum() * mag * if shift > k { -1 } else { 1 };
                    }
                }
                assert_eq!(actual(chunk, col, k), expected);
            }
        }
    }
    let key = akita_types::derive_public_matrix_prefix::<Field>(
        p.inner.len(),
        &akita_types::AkitaSetupSeed::shake256_paged_v1([57; 32]),
    );
    let source = key.as_field_slice();
    for k in [0, 15, n - 1] {
        let mut a = field(0);
        for b in 0..p.blocks {
            for &raw in &compact[b * 41..(b + 1) * 41] {
                let c = raw as i32;
                let code = (c.unsigned_abs() - 1) as usize;
                let shift = (code % 64) * embedding;
                if shift > k {
                    let index = 4 * (b * p.inner.rows * n + n + k - shift);
                    let v = field(scalar_from_words(&inner[index..index + 4]));
                    a += signed(c.signum() * (1 + code as i32 / 64)) * v;
                }
            }
        }
        for col in 0..columns {
            for j in k + 1..n {
                let z = (0..8).map(|chunk| actual(chunk, col, j)).sum::<i32>();
                a -= signed(z) * source[col * n + n + k - j];
            }
        }
        assert_eq!(
            scalar_from_words(&q_a[4 * k..4 * k + 4]),
            a.to_canonical_u128()
        );
    }

    let q = fold.recursive.quotient.read();
    for k in [0, 17, 63] {
        let mut expected = field(0);
        for b in 0..p.blocks {
            for &raw in &compact[b * 41..(b + 1) * 41] {
                let c = raw as i32;
                let code = (c.unsigned_abs() - 1) as usize;
                let shift = code % 64;
                if shift > k {
                    let i = 4 * (b * 64 + 64 + k - shift);
                    expected += signed(c.signum() * (1 + code as i32 / 64))
                        * field(scalar_from_words(&part[i..i + 4]));
                }
            }
        }
        assert_eq!(
            scalar_from_words(&q[4 * k..4 * k + 4]),
            expected.to_canonical_u128()
        );
    }
}

fn check_second_layout(fold: &NativeRootFold, p: &SuccessorProfile, rounds: usize) {
    use akita_challenges::SparseChallengeConfig;
    use akita_params::{
        BlockGeometry, ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentSliceCount,
        CommittedGroupParams, CommittedSourceEncoding, GadgetDigits, GroupCommitPhaseParams,
        GroupOpenPhaseParams, GroupOpeningPlan, InnerCommitMatrixParams, OpenCommitMatrixParams,
        OpeningClaimsLayout, OpeningMethod, OuterCommitMatrixParams, PolynomialGroupLayout,
        RelationQuotientPlan, RelationWitnessGeometry, RingRelationMode, RoleParams, SisMatrixRole,
        SisModulusProfileId, SisTableDigest, SisTableKey, WitnessLayout,
        DEFAULT_SIS_SECURITY_POLICY,
    };
    let recursive = &fold.recursive;
    let sis = |role, n: usize, bound| SisTableKey {
        policy: DEFAULT_SIS_SECURITY_POLICY,
        table_digest: SisTableDigest::CURRENT,
        modulus_profile: SisModulusProfileId::Q128OffsetA7F7,
        role,
        ring_dimension: n as u32,
        coeff_linf_bound: bound,
    };
    let cap = (1u128 << p.log_basis) - 1;
    let inner = InnerCommitMatrixParams::try_new_with_min_rank(
        sis(SisMatrixRole::Inner, p.inner.degree, 6684468),
        p.inner.columns,
    )
    .unwrap();
    let outer = OuterCommitMatrixParams::try_new_with_min_rank(
        sis(SisMatrixRole::Outer, p.outer.degree, cap),
        p.outer.columns,
    )
    .unwrap();
    let opening = OpenCommitMatrixParams::try_new_with_min_rank(
        sis(SisMatrixRole::Open, 64, cap),
        p.opening.columns,
    )
    .unwrap();
    let profile = GroupCommitPhaseParams {
        version: GroupCommitPhaseParams::VERSION,
        group: PolynomialGroupLayout::new(rounds, 1),
        blocks: BlockGeometry::new(p.live / p.inner.degree, p.inner.columns, p.blocks),
        outer_slice_count: CommitmentSliceCount::try_new(p.slices).unwrap(),
        inner: RoleParams::new(GadgetDigits::new(p.log_basis, 1), inner),
        outer: RoleParams::new(GadgetDigits::new(p.log_basis, p.depth as usize), outer),
    };
    let mut params = CommittedGroupParams::try_new(
        vec![GroupOpenPhaseParams {
            profile,
            opening: GroupOpeningPlan {
                opening_method: OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension: 64,
                },
                fold_challenge_config: SparseChallengeConfig {
                    count_pm1: 31,
                    count_pm2: 10,
                },
                log_basis_open: p.log_basis,
                num_digits_open: p.depth as usize,
                num_digits_fold: p.response_depth as usize,
            },
            setup_natural_len: None,
        }],
        opening,
        CommitmentPayloadMode::Compressed,
        RingRelationMode::QuotientLift,
        CommittedSourceEncoding::CanonicalCoefficientTable,
        ChunkedWitnessCfg {
            num_chunks: 8,
            num_activated_levels: 2,
        },
    )
    .unwrap();
    params.successor_block_len = Some(65536);
    params.witness_chunk_ends = p.chunks[1..].iter().map(|&n| n as usize).collect();
    let claims = OpeningClaimsLayout::new(rounds, 1).unwrap();
    let geometry = RelationWitnessGeometry::for_level(&params, &claims, 1).unwrap();
    let layout = WitnessLayout::new(
        &params,
        &claims,
        &geometry,
        8,
        RelationQuotientPlan::for_field_bits(&params, 128).unwrap(),
    )
    .unwrap();
    check_layout(
        &layout,
        &recursive.successor,
        WitnessDigits {
            z: &recursive.response,
            packing: &recursive.quotient,
            a: &recursive.inner_quotient,
            quotients: &recursive.other_quotients,
            commit: &fold.successor.products,
            open: &recursive.products,
            chunks: p.chunks,
            polynomials: 1,
            a_rows: p.inner.rows,
            a_degree: p.inner.degree,
            b_degree: p.outer.degree,
            d_degree: 64,
            b_slices: p.slices,
            retained: 64,
            depth: p.depth,
            basis: p.log_basis,
            alignment: 65536,
        },
    );
}

fn check_layout(
    layout: &akita_params::WitnessLayout,
    successor: &SuccessorCommitment,
    w: WitnessDigits<'_>,
) -> Vec<i8> {
    assert_eq!(layout.live_coeff_len(), successor.live_coefficients());
    let bytes = |b: &Buffer| {
        b.read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .map(|v| v as i8)
            .collect::<Vec<_>>()
    };
    let witness = bytes(&successor.digits);
    let response = bytes(w.z);
    let e = bytes(&w.open[0].source);
    let t = bytes(&w.commit[0].source);
    let mut expected = vec![0i8; witness.len()];
    for unit in layout.units() {
        let z = unit.z_range();
        let start = z.len() * unit.chunk_index();
        expected[z.clone()].copy_from_slice(&response[start..start + z.len()]);
        for poly in 0..w.polynomials {
            for block in unit.global_block_range() {
                for (digits, is_t, ranks, slices, source, role) in [
                    (&e, false, 1, 1, w.retained, w.d_degree),
                    (&t, true, w.a_rows, w.b_slices, w.a_degree, w.b_degree),
                ] {
                    let per_slice = w.chunks[8] as usize / slices;
                    let block_index =
                        (block / per_slice * w.polynomials + poly) * per_slice + block % per_slice;
                    for rank in 0..ranks {
                        for sub in 0..source / role {
                            for digit in 0..w.depth as usize {
                                let start = ((((block_index * ranks + rank) * (source / role)
                                    + sub)
                                    * w.depth as usize)
                                    + digit)
                                    * role;
                                let index = if is_t {
                                    unit.t_coefficient_index(
                                        source,
                                        role,
                                        w.polynomials,
                                        ranks,
                                        w.depth as usize,
                                        poly,
                                        block,
                                        rank,
                                        sub,
                                        digit,
                                        0,
                                    )
                                } else {
                                    unit.e_coefficient_index(
                                        role,
                                        w.polynomials,
                                        w.depth as usize,
                                        poly,
                                        block,
                                        sub,
                                        digit,
                                        0,
                                    )
                                }
                                .unwrap();
                                expected[index..index + role]
                                    .copy_from_slice(&digits[start..start + role]);
                            }
                        }
                    }
                }
            }
        }
    }
    let mut values = [
        w.packing,
        w.a,
        &w.quotients[0],
        &w.quotients[3],
        &w.quotients[1],
        &w.quotients[4],
        &w.quotients[2],
        &w.quotients[5],
    ]
    .into_iter()
    .flat_map(|b| {
        b.read()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| scalar_from_words(w))
            .collect::<Vec<_>>()
    });
    for row in layout.r_rows() {
        for k in 0..row.geometry().physical_coefficient_width() {
            let base = 1i128 << w.basis;
            let v = values.next().unwrap();
            let mut x = if v > MODULUS / 2 {
                -((MODULUS - v) as i128)
            } else {
                v as i128
            };
            for digit in 0..w.depth as usize {
                let d = (x + base / 2).rem_euclid(base) - base / 2;
                x = (x - d) / base;
                expected[row.coefficient_index(digit, 0, k).unwrap()] = d as i8;
            }
        }
    }
    assert!(values.next().is_none());
    for (index, layer) in layout.compression_layers().iter().enumerate() {
        expected[layer.f_spans()[0].1.range()].copy_from_slice(&bytes(&w.commit[index + 1].source));
        expected[layer.h_span().range()].copy_from_slice(&bytes(&w.open[index + 1].source));
    }
    assert!(
        witness == expected,
        "successor table differs from native witness layout"
    );
    witness
}

fn reference_descriptor(variables: usize, columns: usize, seed: [u8; 32]) -> Vec<u8> {
    use akita_config::{
        proof_optimized::fp128::{Field, OneHot},
        recursive_commitment::RecursiveScheduleConfig,
        CommitmentConfig, RecursiveCommitmentConfig, TrustedScheduleCatalog,
    };
    #[derive(Clone)]
    struct K16;
    impl CommitmentConfig for K16 {
        type Field = Field;
        type ExtField = <OneHot as CommitmentConfig>::ExtField;
        const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
            OneHot::RING_DIMENSION_SCHEDULE;

        fn schedule_family_name() -> &'static str {
            "jolt-fp128-onehot-k16-direct-planner"
        }
        fn decomposition() -> akita_params::DecompositionParams {
            OneHot::decomposition()
        }
        fn ring_challenge_config(
            d: usize,
        ) -> std::result::Result<akita_challenges::SparseChallengeConfig, akita_error::AkitaError>
        {
            OneHot::ring_challenge_config(d)
        }
        fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
            OneHot::sis_modulus_profile()
        }
        fn opening_basis_range() -> (u32, u32) {
            OneHot::opening_basis_range()
        }
        fn inner_basis_range() -> (u32, u32) {
            OneHot::inner_basis_range()
        }
        fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
            akita_params::sis::CommittedSourceClass::UnitOneHot {
                source_chunk_size: 16,
            }
        }
    }
    impl RecursiveScheduleConfig for K16 {
        const RECURSIVE_SCHEDULE_FAMILY_NAME: &'static str = "jolt-fp128-onehot-k16";
    }
    type CatalogConfig = RecursiveCommitmentConfig<K16>;
    use akita_params::{BasisMode, ChunkedWitnessCfg, OpeningClaimsLayout};
    let catalog = TrustedScheduleCatalog::<CatalogConfig>::from_artifact_bytes(
        include_bytes!("../parameters/jolt-fp128-onehot-k16-w8r2.aks"),
        ChunkedWitnessCfg {
            num_chunks: 8,
            num_activated_levels: 2,
        },
    )
    .unwrap();
    let layout = OpeningClaimsLayout::new(variables, columns).unwrap();
    let row = catalog
        .catalog()
        .rows()
        .find(|row| row.validate_opening_layout(&layout).is_ok())
        .unwrap();
    let setup = akita_types::AkitaSetupDescriptor {
        max_num_vars: variables,
        max_num_batched_polys: columns,
        num_field_elements: 0,
        setup_seed: akita_types::AkitaSetupSeed::shake256_paged_v1(seed),
    };
    akita_config::transcript_instance_descriptor::<Field, CatalogConfig>(
        &setup,
        &layout,
        row.selection(),
        row.schedule(),
        BasisMode::Lagrange,
        None,
    )
    .unwrap()
    .1
}

#[test]
fn native_descriptor_matches_catalog() {
    for (variables, columns) in [(13, 2), (16, 47)] {
        for seed in [[0; 32], [1; 32], std::array::from_fn(|i| i as u8)] {
            assert_eq!(
                akita_instance_descriptor(variables, columns, seed).unwrap(),
                reference_descriptor(variables, columns, seed),
            );
        }
    }
    assert!(akita_instance_descriptor(13, 47, [0; 32]).is_err());
}

#[test]
fn selective_challenges_match_native_pool() {
    use akita_challenges::{
        FoldChallengeDrawDomain, FoldChallengeFamily, OperatorNormRejection, SparseChallengeConfig,
    };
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
    let metal = Metal::new().unwrap();
    let device = &metal.device;
    let table = binomials(64, 31);
    let mut choose = Buffer::new(device, table.len()).unwrap();
    choose.upload(&table);
    for blocks in [4, 9, 16] {
        let stream = family.stream(blocks).unwrap();
        let count = stream.candidates();
        assert_eq!(stream.candidate_bits(), 131);
        let mut bytes = Vec::new();
        for page in 0..stream.message_len().div_ceil(128) {
            bytes.extend(shake::<128>(&[blocks as u8, page as u8]));
        }
        bytes.truncate(stream.message_len());
        let mut message = Buffer::new(device, bytes.len() / 4 + 1).unwrap();
        let candidates = Buffer::new(device, 42 * count).unwrap();
        let admitted = Buffer::new(device, count).unwrap();
        let output = Buffer::new(device, 42 * blocks).unwrap();
        let mut control = Buffer::new(device, 1).unwrap();
        for reject in [false, true] {
            if reject {
                bytes.fill(255);
            }
            let expected = stream.decode(&bytes).unwrap();
            assert_eq!(expected.is_none(), reject);
            let words: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| u32::from_le_bytes(*x))
                .chain([0])
                .collect();
            message.upload(&words);
            control.upload(&[0]);
            let batch = Batch::new(&metal).unwrap();
            batch.dispatch(
                49,
                &[&message, &choose, &candidates, &admitted],
                [0; 8],
                count,
                32,
            );
            batch.dispatch(
                50,
                &[&candidates, &admitted, &output, &control],
                [count as u32, blocks as u32],
                1,
                32,
            );
            batch.finish().unwrap();
            assert_eq!(control.read()[0], u32::from(reject));
            if let Some(expected) = expected {
                let want: Vec<_> = expected
                    .iter()
                    .flat_map(|c| {
                        c.positions.iter().zip(c.coeffs.iter()).map(|(&p, &c)| {
                            ((p + 1 + 64 * u32::from(c.unsigned_abs() - 1)) as i32
                                * i32::from(c.signum())) as u32
                        })
                    })
                    .collect();
                assert_eq!(output.read(), want);
            }
        }
    }
}

#[test]
fn basis32_range_closes_at_the_packed_witness() {
    use akita_config::proof_optimized::fp128::Field;
    use akita_params::DigitRangePlan;
    let field = |x| unsafe { Field::from_canonical_u128(x) };
    let metal = Metal::new().unwrap();
    let key = metal.prepare_akita_root(13, 2, [0; 32]).unwrap();
    let root = key.commit_resident(&[16; 1024]).unwrap();
    let opening = root.prepare_opening(&[2; 13]).unwrap();
    let n = 12;
    let size = 1 << n;
    let digits: Vec<_> = (0..size)
        .map(|i| ((i * 37 + i / 9) % 32) as i8 - 16)
        .collect();
    let words: Vec<_> = digits
        .as_chunks::<4>()
        .0
        .iter()
        .map(|d| u32::from_le_bytes(d.map(|x| x as u8)))
        .collect();
    let device = &metal.device;
    let mut packed = Buffer::new(device, words.len()).unwrap();
    packed.upload(&words);
    let witness = SuccessorCommitment {
        digits: packed,
        live: size,
        inner: Buffer::new(device, 1).unwrap(),
        products: Vec::new(),
        payload: Vec::new(),
        terminal: None,
    };
    let mut messages = Buffer::new(device, 54).unwrap();
    messages.upload(&[0; 54]);
    let mut challenges = Buffer::new(device, 4 * (n + 1)).unwrap();
    let points: Vec<_> = (0..=n).map(|i| (i + 7) as u128).collect();
    challenges.upload(
        &points
            .iter()
            .copied()
            .flat_map(scalar_words)
            .collect::<Vec<_>>(),
    );
    let mut control = Buffer::new(device, 6).unwrap();
    control.upload(&[0; 6]);
    let scratch = SumcheckScratch::new(device, size).unwrap();
    let batch = Batch::new(&metal).unwrap();
    let proof = opening
        .record_range(
            &batch,
            &witness,
            &messages,
            &challenges,
            &control,
            0,
            &scratch,
            6,
            5,
            true,
            None,
        )
        .unwrap();
    batch.finish().unwrap();
    assert_eq!(control.read()[0], 0);
    let replay = |records: &Buffer, anchor: &[Field], mut claim: Field| {
        let mut point = Vec::with_capacity(n);
        for (record, &a) in records.read().as_chunks::<21>().0.iter().zip(anchor) {
            let coefficients: Vec<_> = record[..16]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| field(scalar_from_words(w)))
                .collect();
            let r = field(scalar_from_words(&record[17..]));
            let sum: Field = coefficients.iter().copied().fold(field(0), |a, b| a + b);
            let value = coefficients.iter().rev().fold(field(0), |a, &b| a * r + b);
            claim = claim - a * sum + r * value;
            point.push(r);
        }
        (point, claim)
    };
    let mut anchor: Vec<_> = points[1..].iter().copied().map(field).collect();
    anchor.rotate_right(6);
    let [product] = proof.products.as_slice() else {
        panic!("one basis-32 product stage")
    };
    let (point, value) = replay(&product.rounds, &anchor, field(0));
    let terminal = product.terminal.read();
    let leaves: Vec<_> = terminal[..16]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| field(scalar_from_words(w)))
        .collect();
    assert_eq!(value, leaves.iter().copied().fold(field(1), |a, b| a * b));
    let gamma = field(scalar_from_words(&terminal[36..40]));
    let plan = DigitRangePlan::new(32).unwrap();
    let weights = plan.interstage_batch_weights(gamma, leaves.len());
    let (query, value) = replay(
        &proof.rounds,
        &point,
        plan.batch_claims(&weights, &leaves).unwrap(),
    );
    let image = field(scalar_from_words(&proof.terminal.read()[..4]));
    let leaf = plan
        .batch_leaf_polynomials(&weights, &plan.leaf_coeffs())
        .unwrap();
    assert_eq!(value, plan.evaluate_leaf_polynomial(&leaf, image));
    let image_direct = digits.iter().enumerate().fold(field(0), |v, (i, &d)| {
        let eq = query.iter().enumerate().fold(field(1), |eq, (k, &r)| {
            eq * if i >> k & 1 == 0 { field(1) - r } else { r }
        });
        let d = i32::from(d);
        v + eq * field((d * (d + 1)) as u128)
    });
    assert_eq!(image, image_direct);
}

fn check_terminal(
    verifier: &mut akita_transcript::VerifierChannel<'_>,
    point: &[akita_config::proof_optimized::fp128::Field],
    opening: akita_config::proof_optimized::fp128::Field,
    t: &[akita_config::proof_optimized::fp128::Field],
    t_digest: [u8; 32],
    key: &[akita_config::proof_optimized::fp128::Field],
) {
    use akita_challenges::{
        FoldChallengeDrawDomain, FoldChallengeFamily, OperatorNormRejection, SparseChallengeConfig,
    };
    use akita_config::proof_optimized::fp128::Field;
    use akita_transcript::{
        field_digest, public_fields, receive_bounded_bytes, receive_field_digest,
        receive_field_group, receive_nonce, ProofChannel, ProtocolSiteId, VerifierTranscript,
    };
    let site = ProtocolSiteId::default();
    let field = |v| unsafe { Field::from_canonical_u128(v) };
    let zero = field(0);
    let one = field(1);
    let signed = |v: i64| {
        if v < 0 {
            zero - field(v.unsigned_abs() as u128)
        } else {
            field(v as u128)
        }
    };
    public_fields(verifier, site, point).unwrap();
    public_fields(verifier, site, &[opening]).unwrap();
    let e = receive_field_group::<Field>(verifier, site, 320).unwrap();
    let e_digest = receive_field_digest(verifier, site).unwrap();
    assert!(receive_nonce(verifier).unwrap() < 4096);
    verifier.check_grind(3).unwrap();
    let stream = FoldChallengeFamily::new(
        FoldChallengeDrawDomain::EvaluationTrace,
        64,
        SparseChallengeConfig {
            count_pm1: 31,
            count_pm2: 11,
        },
        Some(OperatorNormRejection::D64_SELECTIVE_L2),
    )
    .unwrap()
    .stream(6)
    .unwrap();
    let challenges = verifier
        .challenge_message(stream.message_len(), |bytes| stream.decode(bytes))
        .unwrap()
        .unwrap();
    let bytes = receive_bounded_bytes(verifier, site, 24_576).unwrap();
    let z =
        akita_params::golomb_rice::golomb_rice_decode_vec(&bytes, 16_384, 8, 16, 255, Ok).unwrap();
    assert!(z.iter().map(|x| x.unsigned_abs().pow(2)).sum::<u64>() <= 1_668_080_247);
    let z: Vec<_> = z.into_iter().map(signed).collect();
    let eq = |coordinates: &[Field], index: usize| {
        coordinates.iter().enumerate().fold(one, |v, (bit, &x)| {
            v * if index >> bit & 1 == 1 { x } else { one - x }
        })
    };
    let mut residual = [[zero; 64]; 5];
    // A*z, reusing each response coefficient for all four public matrix rows.
    for (column, coeffs) in z.as_chunks::<64>().0.iter().enumerate() {
        let q = eq(&point[6..14], column);
        for (coefficient, &v) in coeffs.iter().enumerate() {
            residual[0][coefficient] += q * v;
            for row in 0..4 {
                let key = &key[(row * 256 + column) * 64..][..64];
                for (j, &a) in key.iter().enumerate() {
                    let k = j + coefficient;
                    if k < 64 {
                        residual[1 + row][k] += a * v;
                    } else {
                        residual[1 + row][k - 64] -= a * v;
                    }
                }
            }
        }
    }
    for (block, coin) in challenges.iter().take(5).enumerate() {
        for (row, column) in residual.iter_mut().enumerate() {
            let input = if row == 0 {
                &e[64 * block..][..64]
            } else {
                &t[64 * (4 * block + row - 1)..][..64]
            };
            for (&shift, &coefficient) in coin.positions.iter().zip(coin.coeffs.iter()) {
                let c = signed(coefficient.into());
                for (i, &v) in input.iter().enumerate() {
                    let k = shift as usize + i;
                    if k < 64 {
                        column[k] -= c * v;
                    } else {
                        column[k - 64] += c * v;
                    }
                }
            }
        }
    }
    // Invert multiplication by the last sparse challenge using one independent
    // negacyclic linear system for both the opening and all four A images.
    let mut system = [[zero; 69]; 64];
    let coin = &challenges[5];
    for (&shift, &coefficient) in coin.positions.iter().zip(coin.coeffs.iter()) {
        for (col, value) in (0..64).map(|col| (col, col + shift as usize)) {
            system[value % 64][col] = signed(if value < 64 {
                coefficient.into()
            } else {
                -i64::from(coefficient)
            });
        }
    }
    for (i, row) in system.iter_mut().enumerate() {
        for (j, rhs) in residual.iter().enumerate() {
            row[64 + j] = rhs[i];
        }
    }
    for i in 0..64 {
        let pivot = (i..64).find(|&j| system[j][i] != zero).unwrap();
        system.swap(i, pivot);
        let mut inv = one;
        for bit in (0..128).rev() {
            inv *= inv;
            if (MODULUS - 2) >> bit & 1 == 1 {
                inv *= system[i][i];
            }
        }
        for x in &mut system[i][i..] {
            *x *= inv;
        }
        let normalized = system[i];
        for (j, row) in system.iter_mut().enumerate() {
            if i == j {
                continue;
            }
            let scale = row[i];
            for (x, &p) in row[i..].iter_mut().zip(&normalized[i..]) {
                *x -= scale * p;
            }
        }
    }
    let last_e: Vec<_> = system.iter().map(|row| row[64]).collect();
    let last_t: Vec<_> = (65..69)
        .flat_map(|j| system.iter().map(move |row| row[j]))
        .collect();
    assert_eq!(field_digest(&last_e), e_digest);
    assert_eq!(field_digest(&last_t), t_digest);
    let evaluation = e
        .as_chunks::<64>()
        .0
        .iter()
        .map(|v| v.as_slice())
        .chain([last_e.as_slice()])
        .enumerate()
        .fold(zero, |sum, (block, values)| {
            let dot = values
                .iter()
                .enumerate()
                .fold(zero, |acc, (i, &v)| acc + v * eq(&point[..6], i));
            sum + dot * eq(&point[14..], block)
        });
    assert_eq!(evaluation, opening);
}

use akita_config::proof_optimized::fp128::Field as NativeField;
struct RangeReplay {
    point: Vec<NativeField>,
    image: NativeField,
    virtual_claim: NativeField,
    eta: NativeField,
    rho: NativeField,
    mix: NativeField,
}

fn reference_field(x: u128) -> NativeField {
    unsafe { NativeField::from_canonical_u128(x) }
}

fn reference_eq(point: &[NativeField]) -> Vec<NativeField> {
    let mut weights = vec![reference_field(1)];
    for &coordinate in point {
        let size = weights.len();
        weights.resize(2 * size, reference_field(0));
        for index in 0..size {
            let upper = weights[index] * coordinate;
            weights[index + size] = upper;
            weights[index] -= upper;
        }
    }
    weights
}

fn reference_dot(a: &[NativeField], b: &[NativeField]) -> NativeField {
    a.iter()
        .zip(b)
        .fold(reference_field(0), |sum, (&x, &y)| sum + x * y)
}

#[allow(clippy::too_many_arguments)]
fn reduced_oracle(
    step: &ReducedStep,
    setup: &[NativeField],
    query: &[NativeField],
    switch: &[NativeField],
    coins: &[akita_challenges::SparseChallenge],
    range: &RangeReplay,
    target: &[NativeField],
) -> (NativeField, NativeField) {
    let zero = reference_field(0);
    let one = reference_field(1);
    let beta = reference_eq(&switch[1 + target.len()..]);
    let powers: Vec<_> = std::iter::successors(Some(one), |&a| Some(a * switch[0]))
        .take(64)
        .collect();
    // Pair the evaluation weights of one witness ring with the projected
    // multiplication by X^j. A wrapped coefficient changes sign.
    let projection = |degree: usize| {
        let local = reference_eq(&target[..degree.ilog2() as usize]);
        (0..degree)
            .map(|j| {
                local.iter().enumerate().fold(zero, |out, (k, &weight)| {
                    let slot = j + k;
                    if slot < degree {
                        out + weight * powers[slot]
                    } else {
                        out - weight * powers[slot - degree]
                    }
                })
            })
            .collect::<Vec<_>>()
    };
    let project = projection(64);
    let local = reference_eq(&target[..6]);
    let high = reference_eq(&target[6..]);
    let opening_lanes = reference_eq(&query[..6]);
    let position_bits = step.positions.ilog2() as usize;
    let positions = reference_eq(&query[6..6 + position_bits]);
    let blocks = reference_eq(&query[6 + position_bits..]);
    let r = reference_eq(&range.point[..6]);
    let virtual_high = reference_eq(&range.point[6..]);
    let same_local = reference_dot(&local, &opening_lanes);
    let virtual_local = reference_dot(&local, &r);
    let scalar = reference_dot(&local, &powers);
    let gadget: Vec<_> =
        std::iter::successors(Some(one), |&a| Some(a * reference_field(1 << step.basis)))
            .take(step.depth as usize)
            .collect();
    let a = step.rank_a;
    let b = 1 + a;
    let d = b + step.rank_b;
    let opening_row = d + if step.compression.is_some() { 5 } else { 1 };
    let fold_depth = step.fold_depth as usize;
    let depth = step.depth as usize;
    let mut linear = zero;
    let mut weights = high.iter().copied();
    let key =
        |degree: usize, slot: usize, width: usize, rows: &[NativeField], proj: &[NativeField]| {
            rows.iter().enumerate().fold(zero, |sum, (row, &weight)| {
                let base = (row * width + slot) * degree;
                sum + weight * reference_dot(&setup[base..base + degree], proj)
            })
        };
    for (slot, &position) in positions.iter().take(step.positions).enumerate() {
        let ring = key(64, slot, step.positions, &beta[1..b], &project);
        let relation =
            range.eta * virtual_high[slot] * virtual_local - ring - beta[0] * position * scalar;
        for &digit in &gadget[..fold_depth] {
            linear += weights.next().unwrap() * digit * relation;
        }
    }
    let coin_values: Vec<_> = coins
        .iter()
        .map(|c| {
            c.positions
                .iter()
                .zip(c.coeffs.iter())
                .fold(zero, |sum, (&pos, &value)| {
                    let product =
                        project[pos as usize] * reference_field(value.unsigned_abs() as u128);
                    if value < 0 {
                        sum - product
                    } else {
                        sum + product
                    }
                })
        })
        .collect();
    for (rank, row, row_weights) in [(1, 0, &beta[d..d + 1]), (a, 1, &beta[b..d])] {
        let width = step.blocks * rank * depth;
        for (block, &coin) in coin_values.iter().enumerate() {
            for r in 0..rank {
                let term = if row == 0 {
                    beta[0] * coin + beta[opening_row] * blocks[block] * same_local
                } else {
                    beta[row + r] * coin
                };
                for (power, &digit) in gadget.iter().enumerate() {
                    let slot = (block * rank + r) * depth + power;
                    linear += weights.next().unwrap()
                        * (digit * term + key(64, slot, width, row_weights, &project));
                }
            }
        }
    }
    let body = 64 * (step.positions * fold_depth + step.blocks * depth * (1 + a));
    if step.compression.is_some() {
        let mut offset = body;
        for (layer, degree) in [32usize, 16].into_iter().enumerate() {
            let project = projection(degree);
            let split = degree.ilog2() as usize;
            let high = reference_eq(&target[split..]);
            let low = reference_eq(&target[..split]);
            for side in 0..2 {
                let (source_degree, source_rank, row) = match (layer, side) {
                    (0, 0) => (64, step.rank_b, b),
                    (0, 1) => (64, 1, d),
                    (_, _) => (32, 1, d + 1 + side),
                };
                let image = source_degree * source_rank;
                let output_row = d + 1 + 2 * layer + side;
                let mut binary = one;
                for digit in 0..128 {
                    for j in (0..image).step_by(degree) {
                        let slot = (digit * image + j) / degree;
                        let image_term = reference_dot(&low, &powers[j % source_degree..])
                            * beta[row + j / source_degree]
                            * binary;
                        let projected = key(
                            degree,
                            slot,
                            128 * image / degree,
                            &beta[output_row..output_row + 1],
                            &project,
                        );
                        linear +=
                            high[(offset + slot * degree) / degree] * (projected - image_term);
                    }
                    binary += binary;
                }
                offset += 128 * image;
            }
        }
        assert_eq!(offset, step.next.live);
    } else {
        assert_eq!(body, step.next.live);
    }
    let both = |from: usize, to: usize| {
        let local = reference_dot(&local, &r);
        high[from / 64..to / 64]
            .iter()
            .zip(&virtual_high[from / 64..to / 64])
            .fold(zero, |s, (&a, &b)| s + a * b)
            * local
    };
    let quadratic = range.mix * both(0, 1 << target.len()) + range.rho * both(body, step.next.live);
    (linear, quadratic)
}

struct LiftPlan {
    a: Matrix,
    b: Matrix,
    d: Matrix,
    slices: usize,
    polys: usize,
    retained: usize,
    basis: u32,
    depth: usize,
    fold_depth: usize,
    chunk_ends: [u32; 9],
    alignment: usize,
}

#[allow(clippy::too_many_arguments)]
fn lifted_oracle(
    p: &LiftPlan,
    setup: &[NativeField],
    query: &[NativeField],
    switch: &[NativeField],
    coins: &[Vec<(usize, i8)>],
    gamma: &[NativeField],
    range: &RangeReplay,
    target: &[NativeField],
) -> (NativeField, NativeField) {
    let zero = reference_field(0);
    let one = reference_field(1);
    let alpha: Vec<_> = std::iter::successors(Some(one), |&a| Some(a * switch[0]))
        .take(2 * p.a.degree + 1)
        .collect();
    let gadget: Vec<_> =
        std::iter::successors(Some(one), |&a| Some(a * reference_field(1 << p.basis)))
            .take(p.depth)
            .collect();
    let beta = reference_eq(&switch[1 + target.len()..]);
    let target_low = reference_eq(&target[..4]);
    let target_high = reference_eq(&target[4..]);
    let range_low = reference_eq(&range.point[..4]);
    let range_high = reference_eq(&range.point[4..]);
    let codegree = p.a.degree.ilog2() as usize;
    let pos_bits = p.a.columns.ilog2() as usize;
    let pos = reference_eq(&query[codegree..codegree + pos_bits]);
    let blocks = reference_eq(&query[codegree + pos_bits..]);
    let embedding = p.a.degree / p.retained;
    let lower_bits = embedding.ilog2() as usize;
    let pack = reference_eq(&query[..lower_bits]);
    let open = reference_eq(&query[lower_bits..codegree]);
    let block_count = p.chunk_ends[8] as usize;
    let slice_blocks = block_count / p.slices;
    let b_row = 1 + p.a.rows;
    let d_row = b_row + p.slices;
    let f_row = d_row + p.d.rows;
    let j_row = f_row + 3;
    let mut linear = zero;
    let mut binary = zero;
    let mut offset = 0;
    let pair = |offset: usize, n: usize, value: &dyn Fn(usize) -> NativeField| {
        let mut result = zero;
        for j in (0..n).step_by(16) {
            let local = (0..16).fold(zero, |sum, k| sum + target_low[k] * value(j + k));
            result += target_high[(offset + j) / 16] * local;
        }
        result
    };
    let mut key_values = std::collections::HashMap::new();
    let mut key = |degree: usize, slot: usize| {
        *key_values
            .entry((degree, slot))
            .or_insert_with(|| reference_dot(&setup[degree * slot..degree * (slot + 1)], &alpha))
    };
    for owned in p.chunk_ends.windows(2) {
        for (position, &pw) in pos.iter().take(p.a.columns).enumerate() {
            let ax = (0..p.a.rows).fold(zero, |sum, row| {
                sum + beta[1 + row] * key(p.a.degree, row * p.a.columns + position)
            });
            for &digit in &gadget[..p.fold_depth] {
                linear -= digit
                    * pair(offset, p.a.degree, &|k| {
                        ax * alpha[k] + pw * beta[0] * pack[k % embedding] * alpha[k / embedding]
                    });
                offset += p.a.degree;
            }
        }
        for is_t in [false, true] {
            let (rank, source_degree, role, per_slice) = if is_t {
                (p.a.rows, p.a.degree, p.b.degree, slice_blocks)
            } else {
                (1, p.retained, p.d.degree, block_count)
            };
            for (poly, &weight) in gamma.iter().take(p.polys).enumerate() {
                for block in owned[0] as usize..owned[1] as usize {
                    let c = coins[poly * block_count + block].iter().fold(
                        zero,
                        |sum, &(where_, coeff)| {
                            let v = alpha[where_ * if is_t { embedding } else { 1 }]
                                * reference_field(coeff.unsigned_abs() as u128);
                            if coeff < 0 {
                                sum - v
                            } else {
                                sum + v
                            }
                        },
                    );
                    let source = (poly * per_slice + block % per_slice)
                        * rank
                        * (source_degree / role)
                        * p.depth;
                    for row in 0..rank {
                        for piece in 0..source_degree / role {
                            for (index, &digit) in gadget.iter().enumerate() {
                                let slot = source
                                    + (row * (source_degree / role) + piece) * p.depth
                                    + index;
                                let key = if is_t {
                                    beta[b_row + block / slice_blocks] * key(role, slot)
                                } else {
                                    (0..p.d.rows).fold(zero, |sum, row| {
                                        sum + beta[d_row + row]
                                            * key(role, row * p.d.columns + slot)
                                    })
                                };
                                let fold = c * beta[if is_t { 1 + row } else { 0 }] * digit;
                                let open_weight = if is_t {
                                    zero
                                } else {
                                    beta[j_row + 1] * weight * blocks[block] * digit
                                };
                                linear += pair(offset, role, &|k| {
                                    let j = piece * role + k;
                                    key * alpha[k]
                                        + fold * alpha[j]
                                        + open_weight * if is_t { zero } else { open[j] }
                                });
                                offset += role;
                            }
                        }
                    }
                }
            }
        }
        offset = offset.next_multiple_of(p.alignment);
    }
    for row in 0..=j_row {
        let degree = match row {
            0 => p.retained,
            r if r < b_row => p.a.degree,
            r if r < d_row => p.b.degree,
            r if r < f_row => p.d.degree,
            r if r <= f_row + 1 => 32,
            _ => 16,
        };
        if row == f_row || row == f_row + 2 {
            let first = row == f_row;
            if first {
                offset = offset.next_multiple_of(p.retained.min(p.b.degree).min(p.d.degree));
            }
            for side in 0..2 {
                let (source_degree, source_rows, source_row) = match (first, side) {
                    (true, 0) => (p.b.degree, p.slices, b_row),
                    (true, 1) => (p.d.degree, p.d.rows, d_row),
                    (_, _) => (32, 1, f_row + side),
                };
                let image = source_degree * source_rows;
                let mut binary_power = one;
                for bit in 0..128 {
                    for j in (0..image).step_by(degree) {
                        let projected = beta[row + side] * key(degree, (bit * image + j) / degree);
                        linear += pair(offset, degree, &|k| {
                            let prev = j + k;
                            projected * alpha[k]
                                - beta[source_row + prev / source_degree]
                                    * binary_power
                                    * alpha[prev % source_degree]
                        });
                        offset += degree;
                    }
                    binary_power += binary_power;
                }
                for i in offset / 16 - 128 * image / 16..offset / 16 {
                    binary += target_high[i] * range_high[i];
                }
            }
        }
        for &digit in &gadget {
            linear -=
                beta[row] * digit * (one + alpha[degree]) * pair(offset, degree, &|i| alpha[i]);
            offset += degree;
        }
    }
    let high = reference_dot(&target_high, &range_high);
    let low = reference_dot(&target_low, &range_low);
    (linear, low * (range.mix * high + range.rho * binary))
}
