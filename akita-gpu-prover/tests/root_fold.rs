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
    use akita_challenges::{FoldChallengeDrawDomain, FoldChallengeFamily, SparseChallengeConfig};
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
        let statement = RootStatement {
            session: b"metal-fold-replay",
            descriptor: b"test descriptor",
        };
        let folded = open.fold_native(statement).unwrap();
        // Independently evaluate coefficients in the high half of the
        // unreduced products, including the identically zero last coefficient.
        let reference = akita_types::derive_public_matrix_prefix::<Field>(
            outer_width.max(polynomials * blocks * (degree / 128) * 43) * 128,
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
        let mut verifier = new_verifier_channel(b"metal-fold-replay", &folded.prefix);
        bind_instance(&mut verifier, b"test descriptor").unwrap();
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
        for index in 0..2 {
            verifier.check_grind(1).unwrap();
            let r = verifier.challenges::<Field>(1).unwrap()[0];
            assert_eq!(
                r.to_canonical_u128(),
                scalar_from_words(&range_words[8 + 4 * index..12 + 4 * index])
            );
        }
        let alpha = challenges[0];
        let beta = equality(&challenges[rounds + 1..]);
        let last = committed.root.profile.inner.rows + committed.root.profile.slices + 6;
        let eval_payload = |bytes: &[u8; 256]| {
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
        let batching = to_field(scalar_from_words(&range_words[12..16]));
        let mut joint = batching * image
            + beta[last - 1] * eval_payload(&open.payload)
            + beta[last - 2] * eval_payload(&committed.payload())
            + beta[last] * scalar;
        let mut next_point = Vec::with_capacity(rounds);
        let messages = folded.sumcheck.rounds.read();
        for round in 0..rounds {
            let c = receive_field_group::<Field>(&mut verifier, site, 3).unwrap();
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
        let w = receive_field_group::<Field>(&mut verifier, site, 1).unwrap()[0];
        let low_point = equality(&next_point[..4]);
        let high_point = equality(&next_point[4..]);
        let evaluate = |words: &[u32], eq: &[Field]| {
            let mut factors = [to_field(0); 3];
            for (weight, row) in eq.iter().zip(words.as_chunks::<12>().0) {
                for (i, col) in row.as_chunks::<4>().0.iter().enumerate() {
                    factors[i] += *weight * to_field(scalar_from_words(col));
                }
            }
            factors
        };
        let basis = folded.sumcheck.weight_basis.read();
        let a = evaluate(&basis[4 * STAGE2_BASIS_LOW..], &low_point);
        let b = evaluate(&folded.sumcheck.weight_lanes.read(), &high_point);
        let want = w * (a[0] * b[0] + a[1] * b[1]) + w * (w + to_field(1)) * a[2] * b[2];
        assert_eq!(joint, want, "Stage 2 combined root output");
        let mut witness_eval = to_field(0);
        for (i, packed) in folded.successor.digits.read().into_iter().enumerate() {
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
        let (next, value) = folded.successor_evaluation();
        assert_eq!(
            next,
            next_point
                .into_iter()
                .map(|x| x.to_canonical_u128())
                .collect::<Vec<_>>()
        );
        assert_eq!(value, w.to_canonical_u128());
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
    assert_eq!(layout.live_coeff_len(), successor.live_coefficients());
    let bytes = |buffer: &Buffer| -> Vec<i8> {
        buffer
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .map(|v| v as i8)
            .collect()
    };
    let witness = bytes(&successor.digits);
    let response = bytes(&fold.witness.response);
    let e = bytes(&open.products[0].source);
    let t = bytes(&root.products[0].source);
    let mut expected = vec![0i8; witness.len()];
    for unit in layout.units() {
        let z = unit.z_range();
        let start = z.len() * unit.chunk_index();
        expected[z.clone()].copy_from_slice(&response[start..start + z.len()]);
        for poly in 0..p.polynomials {
            for block in unit.global_block_range() {
                for (digits, role, ranks, slices) in
                    [(&e, false, 1, 1), (&t, true, p.inner.rows, p.slices)]
                {
                    let slice_blocks = p.blocks / slices;
                    let block_index = (block / slice_blocks * p.polynomials + poly) * slice_blocks
                        + block % slice_blocks;
                    for rank in 0..ranks {
                        for sub in 0..degree / 128 {
                            for digit in 0..43 {
                                let start =
                                    ((((block_index * ranks + rank) * (degree / 128) + sub) * 43)
                                        + digit)
                                        * 128;
                                let index = if role {
                                    unit.t_coefficient_index(
                                        degree,
                                        128,
                                        p.polynomials,
                                        ranks,
                                        43,
                                        poly,
                                        block,
                                        rank,
                                        sub,
                                        digit,
                                        0,
                                    )
                                } else {
                                    unit.e_coefficient_index(
                                        128,
                                        p.polynomials,
                                        43,
                                        poly,
                                        block,
                                        sub,
                                        digit,
                                        0,
                                    )
                                }
                                .unwrap();
                                expected[index..index + 128]
                                    .copy_from_slice(&digits[start..start + 128]);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut quotient_values = Vec::new();
    let unpack = |b: &Buffer| -> Vec<u128> {
        b.read()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| scalar_from_words(w))
            .collect()
    };
    for buffer in [
        &fold.witness.quotient,
        &fold.inner_quotient,
        &fold.relation_quotients[0],
        &fold.relation_quotients[3],
        &fold.relation_quotients[1],
        &fold.relation_quotients[4],
        &fold.relation_quotients[2],
        &fold.relation_quotients[5],
    ] {
        quotient_values.extend(unpack(buffer));
    }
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
    let mut values = quotient_values.into_iter();
    for row in layout.r_rows() {
        for k in 0..row.geometry().physical_coefficient_width() {
            for (digit, value) in balanced(values.next().unwrap(), 3, 43).enumerate() {
                expected[row.coefficient_index(digit, 0, k).unwrap()] = value;
            }
        }
    }
    assert!(values.next().is_none());
    for (index, layer) in layout.compression_layers().iter().enumerate() {
        expected[layer.f_spans()[0].1.range()]
            .copy_from_slice(&bytes(&root.products[index + 1].source));
        expected[layer.h_span().range()].copy_from_slice(&bytes(&open.products[index + 1].source));
    }
    assert!(
        witness == expected,
        "successor table differs from native witness layout"
    );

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
        successor.payload().as_slice(),
        packed
            .into_iter()
            .flat_map(u128::to_le_bytes)
            .collect::<Vec<_>>()
    );
}
