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
