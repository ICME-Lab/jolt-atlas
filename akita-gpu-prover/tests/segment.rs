#![cfg(target_os = "macos")]
use akita_gpu_prover::{Metal, MODULUS};

#[test]
fn akita_root_matches_native_setup_and_schoolbook_ring_products() {
    let metal = Metal::new().unwrap();
    root_reference(&metal, [13, 2, 8, 4, 1, 2, 512, 688]);
    root_reference(&metal, [16, 47, 2, 2, 3, 256, 128, 6063]);
}

fn root_reference(metal: &Metal, layout: [usize; 8]) {
    use akita_config::proof_optimized::fp128::Field;
    use akita_types::{derive_public_matrix_prefix, AkitaSetupSeed};
    let [variables, polynomials, blocks, slices, ranks, columns, degree, outer_columns] = layout;
    let seed = [17; 32];
    let key = metal
        .prepare_akita_root(variables, polynomials, seed)
        .unwrap();
    let positions: Vec<_> = (0..polynomials * (1 << (variables - 4)))
        .map(|i| {
            if polynomials > 2 && !i.is_multiple_of(8195) {
                16
            } else {
                ((i * 19 + i / 7) % 16) as u8
            }
        })
        .collect();
    let committed = key.commit_resident(&positions).unwrap();
    let actual = committed.payload();
    let opening_fields = polynomials * blocks * degree * 43;
    let public = derive_public_matrix_prefix::<Field>(
        (outer_columns * 128)
            .max(columns * degree * ranks)
            .max(opening_fields)
            .max(8 * 1024 * 64),
        &AkitaSetupSeed::shake256_paged_v1(seed),
    );
    let public = public.as_field_slice();
    let field = |n| unsafe { Field::from_canonical_u128(n) };
    let product = |key: &[Field], digits: &[i8], degree: usize| {
        let mut result = vec![field(0); degree];
        for (key, values) in key.chunks_exact(degree).zip(digits.chunks_exact(degree)) {
            for (j, &digit) in values.iter().enumerate().filter(|(_, d)| **d != 0) {
                for (i, &k) in key.iter().enumerate() {
                    let scaled = match digit {
                        1 => k,
                        -1 => field(0) - k,
                        n => {
                            k * field(if n < 0 {
                                MODULUS - u128::from(n.unsigned_abs())
                            } else {
                                n as u128
                            })
                        }
                    };
                    if i + j < degree {
                        result[i + j] += scaled;
                    } else {
                        result[i + j - degree] -= scaled;
                    }
                }
            }
        }
        result
    };
    let images: Vec<Vec<Field>> = positions
        .chunks_exact(columns * degree / 16)
        .map(|block| {
            let dense: Vec<_> = block
                .iter()
                .flat_map(|&address| (0..16).map(move |i| i8::from(i == address)))
                .collect();
            (0..ranks)
                .flat_map(|rank| product(&public[rank * columns * degree..], &dense, degree))
                .collect()
        })
        .collect();
    let digit_ring = |ring: &[Field; 128]| {
        let mut digits = [[0i8; 128]; 43];
        for (i, &x) in ring.iter().enumerate() {
            let value = x.to_canonical_u128();
            let mut signed = if value > MODULUS / 2 {
                -((MODULUS - value) as i128)
            } else {
                value as i128
            };
            for row in &mut digits {
                let d = (signed + 4).rem_euclid(8) - 4;
                row[i] = d as i8;
                signed = (signed - d) / 8;
            }
        }
        digits
    };
    let check_high = |digits: &[i8], degree: usize, actual: &[u128]| {
        assert_eq!(actual.len(), degree);
        for k in [0, degree / 2, degree - 2, degree - 1] {
            let mut sum = field(0);
            for (ring, key) in digits.chunks_exact(degree).zip(public.chunks_exact(degree)) {
                for j in k + 1..degree {
                    let digit = ring[j];
                    if digit != 0 {
                        let v = field(digit.unsigned_abs() as u128) * key[degree + k - j];
                        sum = if digit > 0 { sum + v } else { sum - v };
                    }
                }
            }
            assert_eq!(actual[k], sum.to_canonical_u128());
        }
    };
    let mut outer = Vec::new();
    for slice in 0..slices {
        let mut all = Vec::new();
        for polynomial in 0..polynomials {
            for block in slice * blocks / slices..(slice + 1) * blocks / slices {
                for ring in images[blocks * polynomial + block].as_chunks::<128>().0 {
                    all.extend(digit_ring(ring).into_iter().flatten());
                }
            }
        }
        check_high(
            &all,
            128,
            &committed.compression_quotients()[slice * 128..(slice + 1) * 128],
        );
        outer.extend(product(public, &all, 128));
    }
    let mut bit_layers = Vec::new();
    let mut compress = |mut values: Vec<Field>, mut high: &[u128]| {
        for degree in [32, 16] {
            let mut digits = Vec::with_capacity(values.len() * 128);
            for bit in 0..128 {
                digits.extend(
                    values
                        .iter()
                        .map(|&f| -((((field(0) - f).to_canonical_u128() >> bit) & 1) as i8)),
                );
            }
            check_high(&digits, degree, &high[..degree]);
            high = &high[degree..];
            values = product(public, &digits, degree);
            bit_layers.push(digits);
        }
        values
            .into_iter()
            .flat_map(|x| x.to_canonical_u128().to_le_bytes())
            .collect::<Vec<_>>()
    };
    let want = compress(outer, &committed.compression_quotients()[slices * 128..]);
    assert_eq!(actual.as_slice(), want);
    assert_ne!(actual, [0; 256]);
    let point: Vec<_> = (0..variables).map(|j| (37 + j * 31) as u128).collect();
    let opening = committed.prepare_opening(&point, b"model/session").unwrap();
    use akita_params::{
        BlockGeometry, CommitmentSliceCount, GadgetDigits, GroupCommitPhaseParams,
        InnerCommitMatrixParams, OuterCommitMatrixParams, PolynomialGroupLayout, RoleParams,
        SisMatrixRole, SisModulusProfileId, SisTableDigest, SisTableKey,
        DEFAULT_SIS_SECURITY_POLICY,
    };
    use akita_transcript::{
        bind_instance, new_verifier_channel, public_bytes, public_fields, receive_field_group,
        ProofChannel, ProtocolSiteId, VerifierTranscript,
    };
    use akita_types::proof::{Commitment, CommittedGroup, RingVec};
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
    let layout = successor_layout(
        profile,
        if degree == 512 { 19 } else { 31 },
        variables,
        polynomials,
    );
    let native = CommittedGroup::new(
        profile,
        Commitment::new(RingVec::from_coeffs(
            actual
                .as_chunks::<16>()
                .0
                .iter()
                .map(|&x| field(u128::from_le_bytes(x)))
                .collect(),
        )),
    )
    .unwrap();

    let proof = opening.root_prefix();
    let site = ProtocolSiteId::default();
    let wire = opening.root_relation_prefix();
    let extended = opening.trace_fold_prefix();
    let mut verifier = new_verifier_channel(b"model/session", &extended);
    bind_instance(
        &mut verifier,
        &reference_descriptor(variables, polynomials, seed),
    )
    .unwrap();
    public_bytes(&mut verifier, site, native.digest().as_bytes()).unwrap();
    for v in [&point, &opening.values] {
        public_fields(
            &mut verifier,
            site,
            &v.iter().copied().map(field).collect::<Vec<_>>(),
        )
        .unwrap();
    }
    receive_field_group::<Field>(&mut verifier, site, 16).unwrap();
    verifier.check_grind(polynomials.ilog2() + 1).unwrap();
    let weights = verifier.challenges::<Field>(polynomials).unwrap();
    assert_eq!(akita_transcript::receive_nonce(&mut verifier).unwrap(), 0);
    if polynomials > 2 {
        verifier.check_grind(6).unwrap();
    }
    use akita_challenges::{FoldChallengeDrawDomain, FoldChallengeFamily, SparseChallengeConfig};
    let terms = if degree == 512 { 19 } else { 31 };
    let family = FoldChallengeFamily::new(
        FoldChallengeDrawDomain::SubringCoefficientPacking {
            challenge_subring_dimension: degree,
        },
        degree,
        SparseChallengeConfig::pm1_only(terms),
        None,
    )
    .unwrap();
    let stream = family.stream(polynomials * blocks).unwrap();
    let sparse = verifier
        .challenge_message(stream.message_len(), |bits| {
            Ok(stream.decode(bits)?.unwrap())
        })
        .unwrap();
    let successor = receive_field_group::<Field>(&mut verifier, site, 16).unwrap();
    assert_eq!(
        successor
            .iter()
            .flat_map(|v| v.to_canonical_u128().to_le_bytes())
            .collect::<Vec<_>>(),
        opening.successor_commitment()
    );
    let rounds = layout.live_coeff_len().next_power_of_two().ilog2() as usize;
    let mut points = Vec::new();
    for (bits, n) in [(degree.ilog2() + 1, 1), (5, rounds), (3, 4)] {
        verifier.check_grind(bits).unwrap();
        points.extend(
            verifier
                .challenges::<Field>(n)
                .unwrap()
                .iter()
                .map(|v| v.to_canonical_u128()),
        );
    }
    assert_eq!(points, opening.relation_challenges());
    let mut claim = field(0);
    let mut range_point = Vec::new();
    for j in 0..rounds {
        let a = field(points[1 + (j + rounds - 7) % rounds]);
        let c = receive_field_group::<Field>(&mut verifier, site, 4).unwrap();
        verifier.check_grind(3).unwrap();
        let r = verifier.challenges::<Field>(1).unwrap()[0];
        let sum = c.iter().fold(field(0), |acc, &x| acc + x);
        claim = claim - a * sum + r * c.iter().rev().fold(field(0), |acc, &x| x + r * acc);
        range_point.push(r);
    }
    let image = receive_field_group::<Field>(&mut verifier, site, 1).unwrap()[0];
    assert_eq!(
        claim,
        [0, 2, 6, 12]
            .into_iter()
            .fold(field(1), |acc, v| acc * (image - field(v)))
    );
    let half = rounds / 2;
    let eq_table = |r: &[Field]| {
        let mut v = vec![field(1)];
        for &x in r {
            let n = v.len();
            v.resize(2 * n, field(0));
            for i in 0..n {
                let hi = v[i] * x;
                v[i] -= hi;
                v[i + n] = hi;
            }
        }
        v
    };
    let lo = eq_table(&range_point[..half]);
    let hi = eq_table(&range_point[half..]);
    let expected_image =
        opening
            .successor_digits()
            .iter()
            .enumerate()
            .fold(field(0), |acc, (i, &d)| {
                let v = i32::from(d) * (i32::from(d) + 1);
                if v == 0 {
                    acc
                } else {
                    acc + field(v as u128) * lo[i % lo.len()] * hi[i / lo.len()]
                }
            });
    assert_eq!(expected_image, image);
    let reduce = |proof: &[u8], session: &[u8]| {
        akita_gpu_prover::reduce_root_range(seed, session, &actual, &point, &opening.values, proof)
    };
    let (r, v) = reduce(&proof, b"model/session").unwrap();
    assert_eq!(
        r,
        range_point
            .iter()
            .map(|x| x.to_canonical_u128())
            .collect::<Vec<_>>()
    );
    assert_eq!(v, image.to_canonical_u128());
    assert!(reduce(&proof, b"wrong").is_err());
    assert!(reduce(&proof[..proof.len() - 1], b"model/session").is_err());
    let mut wrong = proof.clone();
    wrong[0] ^= 1;
    assert!(reduce(&wrong, b"model/session").is_err());

    let mut batches = Vec::new();
    for _ in 0..2 {
        verifier.check_grind(1).unwrap();
        batches.push(verifier.challenges::<Field>(1).unwrap()[0]);
    }
    let mix = batches[1];
    let eval = |payload: &[u8]| {
        payload
            .as_chunks::<16>()
            .0
            .iter()
            .rev()
            .fold(field(0), |v, &b| {
                v * field(points[0]) + field(u128::from_le_bytes(b))
            })
    };
    let beta = eq_table(
        &points[1 + rounds..]
            .iter()
            .copied()
            .map(field)
            .collect::<Vec<_>>(),
    );
    let scalar = weights
        .iter()
        .zip(&opening.values)
        .fold(field(0), |v, (&w, &y)| v + w * field(y));
    let last = ranks + slices + 6;
    let joint = mix * image
        + beta[last - 2] * eval(&actual)
        + beta[last - 1] * eval(&opening.payload)
        + beta[last] * scalar;
    let (_, _, verified) = akita_gpu_prover::reduce_root_relation(
        seed,
        b"model/session",
        &actual,
        &point,
        &opening.values,
        &proof,
    )
    .unwrap();
    assert_eq!(joint.to_canonical_u128(), verified);
    assert_eq!(opening.relation_claim(), verified);
    let first = opening.relation_round().map(field);
    assert_eq!(
        first[0] + first.into_iter().sum::<Field>(),
        joint,
        "first full relation polynomial"
    );
    let matrix = public
        .iter()
        .map(|v| v.to_canonical_u128())
        .collect::<Vec<_>>();
    let replay = |proof: &[u8]| {
        akita_gpu_prover::reduce_root_opening(
            seed,
            b"model/session",
            &actual,
            &point,
            &opening.values,
            proof,
            &matrix,
        )
    };
    let (root, target, witness) = replay(&wire).unwrap();
    assert_eq!(
        root.map(|v| v.to_le_bytes()).as_flattened(),
        &opening.successor_commitment()
    );
    for &x in &target {
        receive_field_group::<Field>(&mut verifier, site, 3).unwrap();
        verifier.check_grind(2).unwrap();
        assert_eq!(
            verifier.challenges::<Field>(1).unwrap()[0].to_canonical_u128(),
            x
        );
    }
    assert_eq!(
        receive_field_group::<Field>(&mut verifier, site, 1).unwrap()[0].to_canonical_u128(),
        witness
    );
    public_fields(
        &mut verifier,
        site,
        &target.iter().copied().map(field).collect::<Vec<_>>(),
    )
    .unwrap();
    public_fields(&mut verifier, site, &[field(witness)]).unwrap();
    let incoming = receive_field_group::<Field>(&mut verifier, site, 16).unwrap();
    assert_eq!(
        incoming
            .iter()
            .flat_map(|x| x.to_canonical_u128().to_le_bytes())
            .collect::<Vec<_>>(),
        opening.successor_evaluation_commitment()
    );
    let (n, c, basis, depth, ends) = if variables == 16 {
        (64, 512, 3, 4, [0, 3, 6, 9, 44, 47, 50, 53, 92usize])
    } else {
        (128, 256, 6, 2, [0, 3, 6, 9, 12, 15, 18, 21, 30usize])
    };
    assert_eq!(
        akita_transcript::receive_nonce(&mut verifier).unwrap(),
        opening.recursive_nonces[0]
    );
    verifier
        .check_grind(ends[8].next_power_of_two().ilog2())
        .unwrap();
    let stream = FoldChallengeFamily::new(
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
    .unwrap()
    .stream(ends[8])
    .unwrap();
    let native = verifier
        .challenge_message(stream.message_len(), |b| stream.decode(b))
        .unwrap()
        .unwrap();
    assert_eq!(native.len(), opening.recursive_challenges().len());
    for (coin, actual) in native.iter().zip(opening.recursive_challenges()) {
        let mut bits = [0i8; 64];
        for (&j, &v) in coin.positions.iter().zip(coin.coeffs.iter()) {
            bits[j as usize] = v;
        }
        assert_eq!(actual, &bits);
    }
    let z = opening.recursive_response_digits();
    let digits = opening.successor_digits();
    for chunk in 0..8 {
        for col in 0..c {
            for k in 0..n {
                let want = (ends[chunk]..ends[chunk + 1]).fold(0, |acc, block| {
                    native[block]
                        .positions
                        .iter()
                        .zip(&native[block].coeffs)
                        .fold(acc, |acc, (&j, &v)| {
                            let shift = (j as usize) * (n / 64);
                            let digit = digits
                                .get((block * c + col) * n + (n + k - shift) % n)
                                .copied()
                                .unwrap_or(0);
                            acc + i32::from(digit) * i32::from(v) * if shift > k { -1 } else { 1 }
                        })
                });
                let actual = (0..depth)
                    .map(|j| i32::from(z[((chunk * c + col) * depth + j) * n + k]) << (basis * j))
                    .sum::<i32>();
                assert_eq!(actual, want);
            }
        }
    }
    let wire_root = receive_field_group::<Field>(&mut verifier, site, 16).unwrap();
    assert_eq!(
        wire_root
            .iter()
            .flat_map(|f| f.to_canonical_u128().to_le_bytes())
            .collect::<Vec<_>>(),
        opening.recursive_commitment()
    );
    assert_eq!(
        opening.recursive_witness().len(),
        if variables == 13 { 1172672 } else { 3013568 }
    );
    let check_range = |wire: &[u8]| {
        akita_gpu_prover::reduce_recursive_range(
            seed,
            b"model/session",
            &actual,
            &point,
            &opening.values,
            wire,
            &matrix,
        )
    };
    let mut bytes = opening.recursive_range_prefix();
    let (bound, point2, image2, joint2) = check_range(&bytes).unwrap();
    verifier.check_grind(n.ilog2() + 1).unwrap();
    verifier.challenges::<Field>(1).unwrap();
    verifier.check_grind(5).unwrap();
    let mut anchor = verifier.challenges::<Field>(point2.len()).unwrap();
    anchor.rotate_right(6);
    verifier.check_grind(3).unwrap();
    verifier.challenges::<Field>(4).unwrap();
    let plan = akita_params::DigitRangePlan::new(1 << basis).unwrap();
    let mut batch = vec![field(1)];
    let mut v = field(0);
    for &arity in plan.product_stage_arities().iter().chain([4].iter()) {
        for a in &mut anchor {
            let c = receive_field_group::<Field>(&mut verifier, site, arity).unwrap();
            verifier
                .check_grind(if arity == 2 { 2 } else { 3 })
                .unwrap();
            let x = verifier.challenges::<Field>(1).unwrap()[0];
            v = v - *a * c.iter().copied().sum::<Field>()
                + x * c.iter().rev().fold(field(0), |s, &c| s * x + c);
            *a = x;
        }
        if batch.len() == plan.leaf_factor_count() {
            let leaf = receive_field_group::<Field>(&mut verifier, site, 1).unwrap()[0];
            assert_eq!(
                v,
                plan.evaluate_leaf_polynomial(
                    &plan
                        .batch_leaf_polynomials(&batch, &plan.leaf_coeffs())
                        .unwrap(),
                    leaf
                )
            );
            assert_eq!(leaf.to_canonical_u128(), image2);
        } else {
            let values =
                receive_field_group::<Field>(&mut verifier, site, batch.len() * arity).unwrap();
            assert_eq!(
                v,
                batch
                    .iter()
                    .zip(values.chunks_exact(arity))
                    .fold(field(0), |s, (&w, t)| s + t.iter().fold(w, |p, &x| p * x))
            );
            verifier
                .check_grind(if arity == 2 { 1 } else { 3 })
                .unwrap();
            batch = plan.interstage_batch_weights(
                verifier.challenges::<Field>(1).unwrap()[0],
                values.len(),
            );
            v = plan.batch_claims(&batch, &values).unwrap();
        }
    }
    assert_eq!(
        anchor
            .iter()
            .map(|x| x.to_canonical_u128())
            .collect::<Vec<_>>(),
        point2
    );
    for _ in 0..2 {
        verifier.check_grind(1).unwrap();
        verifier.challenges::<Field>(1).unwrap();
    }
    assert_eq!(joint2, opening.recursive_relation_claim());
    assert_eq!(
        bound.map(u128::to_le_bytes).as_flattened(),
        &opening.recursive_commitment()
    );
    let low = eq_table(&point2[..8].iter().copied().map(field).collect::<Vec<_>>());
    let high = eq_table(&point2[8..].iter().copied().map(field).collect::<Vec<_>>());
    let mut direct = field(0);
    for (i, &digit) in opening.recursive_witness().iter().enumerate() {
        let d = i32::from(digit);
        if d != 0 && d != -1 {
            direct += low[i % 256] * high[i / 256] * field((d * (d + 1)) as u128);
        }
    }
    assert_eq!(image2, direct.to_canonical_u128());
    let mut relation = opening.recursive_relation_prefix();
    let verify_relation = |wire: &[u8]| {
        akita_gpu_prover::reduce_recursive_relation(
            seed,
            b"model/session",
            &actual,
            &point,
            &opening.values,
            wire,
            &matrix,
        )
    };
    let (root3, p3, v3) = verify_relation(&relation).unwrap();
    assert_eq!(root3, bound);
    let eq3 = eq_table(&p3.iter().copied().map(field).collect::<Vec<_>>());
    let expected = opening
        .recursive_witness()
        .iter()
        .zip(eq3)
        .fold(field(0), |s, (&x, e)| {
            if x < 0 {
                s - e * field(x.unsigned_abs() as u128)
            } else {
                s + e * field(x as u128)
            }
        });
    assert_eq!(v3, expected.to_canonical_u128());
    let eval_digits = |src: &[i8], point: &[u128], basis: usize| {
        let cols = eq_table(&point[6..16].iter().copied().map(field).collect::<Vec<_>>());
        let mut digits = Vec::new();
        let depth_open = 128usize.div_ceil(basis);
        for block in src.chunks(65536) {
            let mut rows = [field(0); 64];
            for (row, &weight) in block.chunks_exact(64).zip(&cols) {
                for (acc, &x) in rows.iter_mut().zip(row) {
                    let w = weight * field(x.unsigned_abs() as u128);
                    if x < 0 {
                        *acc -= w;
                    } else {
                        *acc += w;
                    }
                }
            }
            let start = digits.len();
            digits.resize(start + 64 * depth_open, 0);
            for (k, row) in rows.into_iter().enumerate() {
                let x = row.to_canonical_u128();
                let mut n = if x > MODULUS / 2 {
                    -((MODULUS - x) as i128)
                } else {
                    x as i128
                };
                let radix = 1i128 << basis;
                for j in 0..depth_open {
                    let d = (n + radix / 2).rem_euclid(radix) - radix / 2;
                    digits[start + j * 64 + k] = d as i8;
                    n = (n - d) / radix;
                }
            }
        }
        digits
    };
    {
        for &r in &p3 {
            receive_field_group::<Field>(&mut verifier, site, 3).unwrap();
            verifier.check_grind(2).unwrap();
            assert_eq!(verifier.challenges::<Field>(1).unwrap(), [field(r)]);
        }
        assert_eq!(
            receive_field_group::<Field>(&mut verifier, site, 1).unwrap(),
            [field(v3)]
        );
        public_fields(
            &mut verifier,
            site,
            &p3.iter().copied().map(field).collect::<Vec<_>>(),
        )
        .unwrap();
        public_fields(&mut verifier, site, &[field(v3)]).unwrap();
        let src = opening.recursive_witness();
        let blocks = src.len().div_ceil(65536);
        let digits = eval_digits(src, &p3, basis);
        let k = opening.trace_response_digits().len();
        assert_eq!(&opening.trace_witness()[k..k + digits.len()], digits);
        let outer = if variables == 13 { 128 } else { 64 };
        let body_end = k + digits.len() * (1 + if variables == 13 { 8 } else { 5 });
        let mut image = product(public, &digits, 64);
        for degree in [32, 16] {
            let bits: Vec<_> = (0..128)
                .flat_map(|bit| {
                    image
                        .iter()
                        .map(move |&x| -(((field(0) - x).to_canonical_u128() >> bit & 1) as i8))
                })
                .collect();
            let start = body_end + 128 * if degree == 32 { outer } else { outer + 64 + 32 };
            assert_eq!(&opening.trace_witness()[start..start + bits.len()], bits);
            image = product(public, &bits, degree);
        }
        assert_eq!(
            receive_field_group::<Field>(&mut verifier, site, 16).unwrap(),
            image
        );
        akita_transcript::receive_nonce(&mut verifier).unwrap();
        verifier
            .check_grind(blocks.next_power_of_two().ilog2())
            .unwrap();
        let stream = FoldChallengeFamily::new(
            FoldChallengeDrawDomain::EvaluationTrace,
            64,
            SparseChallengeConfig {
                count_pm1: 31,
                count_pm2: 10,
            },
            None,
        )
        .unwrap()
        .stream(blocks)
        .unwrap();
        let coins = verifier
            .challenge_message(stream.message_len(), |b| stream.decode(b))
            .unwrap()
            .unwrap();
        let mut response = vec![0i32; 65536];
        for (x, coin) in src.chunks(65536).zip(coins) {
            for (&shift, &v) in coin.positions.iter().zip(&coin.coeffs) {
                for (i, &digit) in x.iter().enumerate() {
                    let j = (i & 63) + shift as usize;
                    let d = i32::from(digit) * i32::from(v);
                    response[(i & !63) + (j & 63)] += if j >= 64 { -d } else { d };
                }
            }
        }
        let trace_depth = opening.trace_response_digits().len() / 65536;
        for (i, &n) in response.iter().enumerate() {
            let actual = (0..trace_depth).rev().fold(0, |a, j| {
                (a << basis)
                    + i32::from(
                        opening.trace_response_digits()[((i / 64) * trace_depth + j) * 64 + i % 64],
                    )
            });
            assert_eq!(actual, n);
        }
    }
    let mut wire = opening.trace_range_prefix();
    let check = |proof: &[u8]| {
        akita_gpu_prover::reduce_trace_range(
            seed,
            b"model/session",
            &actual,
            &point,
            &opening.values,
            proof,
            &matrix,
        )
    };
    let (commitment, coords, trace_image) = check(&wire).unwrap();
    assert_eq!(
        commitment.map(u128::to_le_bytes).as_flattened(),
        &opening.trace_commitment()
    );
    let eq = eq_table(&coords.into_iter().map(field).collect::<Vec<_>>());
    let direct = opening
        .trace_witness()
        .iter()
        .zip(eq)
        .fold(field(0), |sum, (&digit, weight)| {
            let x = i32::from(digit);
            sum + weight * field((x * (x + 1)) as u128)
        });
    assert_eq!(trace_image, direct.to_canonical_u128());
    let mut relation_wire = opening.trace_relation_prefix();
    let verify_trace = |wire: &[u8]| {
        akita_gpu_prover::reduce_trace_relation(
            seed,
            b"model/session",
            &actual,
            &point,
            &opening.values,
            wire,
            &matrix,
        )
    };
    let (root, coords, opened) = verify_trace(&relation_wire).unwrap();
    assert_eq!(root, commitment);
    {
        let radix = if variables == 13 { 6 } else { 5 };
        let digits = eval_digits(opening.trace_witness(), &coords, radix);
        let mut image = product(public, &digits, 64);
        for degree in [32, 16] {
            let bits: Vec<_> = (0..128)
                .flat_map(|bit| {
                    image
                        .iter()
                        .map(move |&x| -(((field(0) - x).to_canonical_u128() >> bit & 1) as i8))
                })
                .collect();
            image = product(public, &bits, degree);
        }
        let bytes: Vec<_> = image
            .iter()
            .flat_map(|x| x.to_canonical_u128().to_le_bytes())
            .collect();
        assert_eq!(bytes.as_slice(), opening.next_evaluation_commitment());
    }
    let third = opening.third_fold_prefix();
    let (raw_root, coins) = akita_gpu_prover::read_third_fold(
        seed,
        b"model/session",
        &actual,
        &point,
        &opening.values,
        &third,
        &matrix,
    )
    .unwrap();
    let base = if variables == 13 { 64 } else { 32 };
    let mut response = vec![0i32; 65536];
    for (coin, block) in coins.iter().zip(opening.trace_witness().chunks(65536)) {
        for (shift, &v) in coin.iter().enumerate().filter(|&(_, v)| *v != 0) {
            for (i, &x) in block.iter().enumerate() {
                let k = (i % 64) + shift;
                response[(i & !63) + (k % 64)] +=
                    (if k >= 64 { -1 } else { 1 }) * i32::from(v) * i32::from(x);
            }
        }
    }
    if variables == 16 {
        let norm: u64 = response
            .iter()
            .map(|&x| u64::from(x.unsigned_abs()).pow(2))
            .sum();
        assert!(norm <= 402091717);
    }
    assert_eq!(
        opening.third_witness().len(),
        if variables == 13 { 222976 } else { 288768 }
    );
    for (i, &x) in response.iter().enumerate() {
        let j = (i / 64) * 128 + i % 64;
        let z = opening.third_witness();
        assert_eq!(i32::from(z[j]) + base * i32::from(z[j + 64]), x);
    }
    let mut range3 = opening.third_range_prefix();
    let reduce = |p: &[u8]| {
        akita_gpu_prover::reduce_third_range(
            seed,
            b"model/session",
            &actual,
            &point,
            &opening.values,
            p,
            &matrix,
        )
    };
    let (q, image3, z) = reduce(&range3).unwrap();
    let w = eq_table(&q.iter().copied().map(field).collect::<Vec<_>>());
    let expected = opening
        .third_witness()
        .iter()
        .zip(&w)
        .fold(field(0), |s, (&d, &e)| {
            let x = i32::from(d);
            s + e * field((x * (x + 1)) as u128)
        });
    assert_eq!(field(image3), expected);
    if let Some(z) = z {
        let direct = response.iter().zip(w).fold(field(0), |s, (&v, e)| {
            let x = e * field(v.unsigned_abs() as u128);
            if v < 0 {
                s - x
            } else {
                s + x
            }
        });
        assert_eq!(field(z), direct);
    } else {
        assert_eq!(variables, 13);
    }
    range3[opening.third_fold_prefix().len() + 16] ^= 1;
    assert!(reduce(&range3).is_err());
    let mut proof3 = opening.third_relation_prefix();
    let verify3 = |wire: &[u8]| {
        akita_gpu_prover::reduce_third_relation(
            seed,
            b"model/session",
            &actual,
            &point,
            &opening.values,
            wire,
            &matrix,
        )
    };
    let (r, q, v) = verify3(&proof3).unwrap();
    assert_eq!(r, raw_root);
    let weights3 = eq_table(&q.into_iter().map(field).collect::<Vec<_>>());
    let check3 = opening
        .third_witness()
        .iter()
        .zip(weights3)
        .fold(field(0), |s, (&d, w)| {
            let x = w * field(d.unsigned_abs() as u128);
            if d < 0 {
                s - x
            } else {
                s + x
            }
        });
    assert_eq!(field(v), check3);
    *proof3.last_mut().unwrap() ^= 1;
    assert!(verify3(&proof3).is_err());
    let mut full = opening.proof();
    let verifier_key = akita_gpu_prover::VerifierKey::new(seed);
    let verify_full = |proof: &[u8]| {
        akita_gpu_prover::verify_opening(
            &verifier_key,
            b"model/session",
            &actual,
            &point,
            &opening.values,
            proof,
        )
    };
    verify_full(&full).unwrap();
    *full.last_mut().unwrap() ^= 1;
    assert!(verify_full(&full).is_err());
    let trace_weights = eq_table(&coords.into_iter().map(field).collect::<Vec<_>>());
    let expected =
        trace_weights
            .into_iter()
            .zip(opening.trace_witness())
            .fold(field(0), |s, (w, &d)| {
                let z = w * field(d.unsigned_abs() as u128);
                if d < 0 {
                    s - z
                } else {
                    s + z
                }
            });
    assert_eq!(field(opened), expected);
    *relation_wire.last_mut().unwrap() ^= 1;
    assert!(verify_trace(&relation_wire).is_err());
    wire[opening.trace_fold_prefix().len() - 32] ^= 1;
    assert!(check(&wire).is_err());
    let i = relation.len() - 16;
    relation[i] ^= 1;
    assert!(verify_relation(&relation).is_err());
    let last = bytes.len() - 18;
    bytes[last] ^= 1;
    assert!(check_range(&bytes).is_err());
    let halves = target
        .chunks(rounds.div_ceil(2))
        .map(|v| eq_table(&v.iter().copied().map(field).collect::<Vec<_>>()))
        .collect::<Vec<_>>();
    let expected_w = opening
        .successor_digits()
        .iter()
        .enumerate()
        .fold(field(0), |v, (i, &d)| {
            let x = field(u128::from(d.unsigned_abs()))
                * halves[0][i % halves[0].len()]
                * halves[1][i / halves[0].len()];
            if d < 0 {
                v - x
            } else {
                v + x
            }
        });
    assert_eq!(witness, expected_w.to_canonical_u128());
    let mut bad = wire;
    *bad.last_mut().unwrap() ^= 1;
    assert!(replay(&bad).is_err());
    let signed: Vec<i16> = sparse
        .iter()
        .flat_map(|c| {
            c.positions
                .iter()
                .zip(c.coeffs.iter())
                .map(|(&p, &s)| (p as i16 + 1) * s as i16)
        })
        .collect();
    assert_eq!(signed, opening.sparse_challenges());
    assert_eq!(
        weights
            .iter()
            .map(|x| x.to_canonical_u128())
            .collect::<Vec<_>>(),
        opening.mixing_weights()
    );
    assert!(committed
        .prepare_opening(&point[..point.len() - 1], b"model/session")
        .is_err());
    let eq = |coordinates: &[u128], index: usize| {
        coordinates.iter().enumerate().fold(field(1), |w, (j, &r)| {
            let r = field(r);
            w * if index >> j & 1 == 1 { r } else { field(1) - r }
        })
    };
    let evals: Vec<_> = positions
        .chunks_exact(1 << (variables - 4))
        .map(|addresses| {
            addresses
                .iter()
                .enumerate()
                .filter(|(_, address)| **address < 16)
                .fold(field(0), |value, (i, &address)| {
                    value + eq(&point, 16 * i + address as usize)
                })
                .to_canonical_u128()
        })
        .collect();
    assert_eq!(opening.values, evals);
    let coefficient_bits = degree.ilog2() as usize;
    let position_bits = columns.ilog2() as usize;
    let position_weights: Vec<_> = (0..columns)
        .map(|i| {
            eq(
                &point[coefficient_bits..coefficient_bits + position_bits],
                i,
            )
        })
        .collect();
    let mut e = Vec::new();
    let mut z = vec![0i32; 8 * columns * degree];
    let mut high = vec![field(0); (ranks + 1) * degree];
    for (g, block) in positions.chunks_exact(degree * columns / 16).enumerate() {
        let chunk = ((g % blocks + 1) * 8 - 1) / blocks;
        let coins = &signed[g * terms..(g + 1) * terms];
        let mut partial = vec![field(0); degree];
        for (position, addresses) in block.chunks_exact(degree / 16).enumerate() {
            for (index, &address) in addresses
                .iter()
                .enumerate()
                .filter(|(_, address)| **address < 16)
            {
                let j = 16 * index + address as usize;
                partial[j] += position_weights[position];
                for &coin in coins {
                    let k = j + coin.unsigned_abs() as usize - 1;
                    let sign = coin.signum() as i32;
                    z[(chunk * columns + position) * degree + k % degree] +=
                        if k >= degree { -sign } else { sign };
                }
            }
        }
        for &coin in coins {
            let shift = coin.unsigned_abs() as usize - 1;
            for k in 0..shift {
                let j = degree + k - shift;
                for role in 0..=ranks {
                    let value = if role == 0 {
                        partial[j]
                    } else {
                        images[g][(role - 1) * degree + j]
                    };
                    let entry = &mut high[role * degree + k];
                    *entry = if coin > 0 {
                        *entry + value
                    } else {
                        *entry - value
                    };
                }
            }
        }
        for ring in partial.as_chunks::<128>().0 {
            e.extend(digit_ring(ring).into_iter().flatten());
        }
    }
    let depth = if degree == 512 { 2 } else { 3 };
    for (i, &want) in z.iter().enumerate() {
        let out = opening.response_digits();
        let v: i32 = (0..depth)
            .map(|l| (out[(i / degree * depth + l) * degree + i % degree] as i32) << (3 * l))
            .sum();
        assert_eq!(v, want);
    }
    for role in 1..=ranks {
        for c in 0..columns {
            for j in 1..degree {
                let coeff: i32 = (0..8)
                    .map(|chunk| z[(chunk * columns + c) * degree + j])
                    .sum();
                if coeff == 0 {
                    continue;
                }
                for k in 0..j {
                    let product = field(coeff.unsigned_abs() as u128)
                        * public[((role - 1) * columns + c) * degree + degree + k - j];
                    let entry = &mut high[role * degree + k];
                    *entry = if coeff > 0 {
                        *entry - product
                    } else {
                        *entry + product
                    };
                }
            }
        }
    }
    assert_eq!(
        opening.fold_quotients(),
        high.iter()
            .map(|v| v.to_canonical_u128())
            .collect::<Vec<_>>()
    );
    check_high(&e, 128, &opening.compression_quotients()[..128]);
    assert_eq!(
        opening.payload.as_slice(),
        compress(
            product(public, &e, 128),
            &opening.compression_quotients()[128..]
        )
    );
    let mut expected = vec![0; layout.live_coeff_len()];
    for unit in layout.units() {
        let chunk = unit.chunk_index();
        let range = unit.z_range();
        let width = range.len();
        expected[range]
            .copy_from_slice(&opening.response_digits()[chunk * width..(chunk + 1) * width]);
        for block in unit.global_block_range() {
            for poly in 0..polynomials {
                let g = poly * blocks + block;
                for sub in 0..degree / 128 {
                    for digit in 0..43 {
                        let dst = unit
                            .e_coefficient_index(128, polynomials, 43, poly, block, sub, digit, 0)
                            .unwrap();
                        let src = ((g * degree / 128 + sub) * 43 + digit) * 128;
                        expected[dst..dst + 128].copy_from_slice(&e[src..src + 128]);
                    }
                }
                for (row, ring) in images[g].as_chunks::<128>().0.iter().enumerate() {
                    for (j, values) in digit_ring(ring).iter().enumerate() {
                        let dst = unit
                            .t_coefficient_index(
                                degree,
                                128,
                                polynomials,
                                ranks,
                                43,
                                poly,
                                block,
                                row / (degree / 128),
                                row % (degree / 128),
                                j,
                                0,
                            )
                            .unwrap();
                        expected[dst..dst + 128].copy_from_slice(values);
                    }
                }
            }
        }
    }
    let com = committed.compression_quotients();
    let eval = opening.compression_quotients();
    let tail = slices * 128;
    let mut q = [
        opening.fold_quotients(),
        &com[..tail],
        &eval[..128],
        &com[tail..tail + 32],
        &eval[128..160],
        &com[tail + 32..],
        &eval[160..],
    ]
    .into_iter()
    .flatten();
    for row in layout.r_rows() {
        for k in 0..row.geometry().physical_coefficient_width() {
            let x = *q.next().unwrap();
            let mut value = if x > MODULUS / 2 {
                -((MODULUS - x) as i128)
            } else {
                x as i128
            };
            for j in 0..43 {
                let digit = (value + 4).rem_euclid(8) - 4;
                value = (value - digit) / 8;
                expected[row.coefficient_index(j, 0, k).unwrap()] = digit as i8;
            }
        }
    }
    assert!(q.next().is_none());
    for (i, layer) in layout.compression_layers().iter().enumerate() {
        expected[layer.f_spans()[0].1.range()].copy_from_slice(&bit_layers[i]);
        expected[layer.h_span().range()].copy_from_slice(&bit_layers[2 + i]);
    }
    assert_eq!(opening.successor_digits().len(), expected.len());
    assert_eq!(
        opening
            .successor_digits()
            .iter()
            .zip(expected.iter().copied())
            .position(|(a, b)| *a != b),
        None
    );
    let (nd, nc, nr, nb, ns, bits, levels) = if variables == 13 {
        (128, 256, 3, 30, 1, 6, 22)
    } else {
        (64, 512, 6, 92, 2, 3, 43)
    };
    let binary = layout
        .compression_layers()
        .iter()
        .flat_map(|l| {
            l.f_spans()
                .iter()
                .map(|s| s.1.range())
                .chain(std::iter::once(l.h_span().range()))
        })
        .collect::<Vec<_>>();
    let anchor: Vec<_> = range_point.iter().map(|x| x.to_canonical_u128()).collect();
    let successor_point = target;
    let target = vec![field(3); rounds];
    let tlo = eq_table(&target[..half]);
    let thi = eq_table(&target[half..]);
    let restricted = binary
        .iter()
        .flat_map(|r| r.clone())
        .fold(field(0), |v, i| {
            v + lo[i % lo.len()] * hi[i / lo.len()] * tlo[i % lo.len()] * thi[i / lo.len()]
        });
    let total = target
        .iter()
        .zip(&range_point)
        .fold(field(1), |v, (&x, &r)| {
            v * ((field(1) - x) * (field(1) - r) + x * r)
        });
    assert_eq!(
        akita_gpu_prover::root_digit_weight(
            &anchor,
            &vec![3; rounds],
            batches[0].to_canonical_u128(),
            mix.to_canonical_u128()
        )
        .unwrap(),
        (mix * total + batches[0] * restricted).to_canonical_u128()
    );
    let low = eq_table(&range_point[1..half]);
    let coeff = opening.relation_digit_round().map(field);
    assert_eq!(coeff[0] + coeff.iter().copied().sum::<Field>(), mix * image);
    for x in [2u128, 7] {
        let mut at = field(0);
        for (i, pair) in expected.chunks_exact(2).enumerate() {
            let v = pair[0] as i64 + x as i64 * (pair[1] as i64 - pair[0] as i64);
            let square = v * (v + 1);
            if square != 0 {
                let k = if binary.iter().any(|s| s.contains(&(2 * i))) {
                    mix + batches[0]
                } else {
                    mix
                };
                at += k * field(square as u128) * low[i % low.len()] * hi[i / low.len()];
            }
        }
        let r = range_point[0];
        at *= (field(1) - r) * (field(1) - field(x)) + r * field(x);
        assert_eq!(
            at,
            coeff.iter().rev().fold(field(0), |v, &c| v * field(x) + c)
        );
    }
    expected.resize(nb * nc * nd, 0);
    let columns = eq_table(
        &successor_point[nd.ilog2() as usize..(nd * nc).ilog2() as usize]
            .iter()
            .copied()
            .map(field)
            .collect::<Vec<_>>(),
    );
    let mut e_digits = Vec::new();
    let mut eval_source = Vec::new();
    let mut inner_source = Vec::new();
    for block in expected.chunks_exact(nc * nd) {
        let mut ring = vec![field(0); 64];
        for (col, row) in block.chunks_exact(nd).enumerate() {
            for (k, digits) in row.chunks_exact(nd / 64).enumerate() {
                let signed = |d: i8| {
                    if d < 0 {
                        field(0) - field(d.unsigned_abs() as u128)
                    } else {
                        field(d as u128)
                    }
                };
                let mut v = signed(digits[0]);
                if nd == 128 {
                    v += (signed(digits[1]) - v) * field(successor_point[0]);
                }
                ring[k] += columns[col] * v;
            }
        }
        eval_source.extend_from_slice(&ring);
        let offset = e_digits.len();
        e_digits.resize(offset + 64 * levels, 0);
        for (k, v) in ring.into_iter().enumerate() {
            let x = v.to_canonical_u128();
            let mut val = if x > MODULUS / 2 {
                -((MODULUS - x) as i128)
            } else {
                x as i128
            };
            for j in 0..levels {
                let radix = 1i128 << bits;
                let digit = (val + radix / 2).rem_euclid(radix) - radix / 2;
                e_digits[offset + j * 64 + k] = digit as i8;
                val = (val - digit) / radix;
            }
        }
    }
    let second = opening.recursive_witness();
    let chunk_z = opening.recursive_response_digits().len() / 8;
    let mut cursor = 0usize;
    let mut t_start = [0usize; 8];
    for (chunk, blocks) in ends.windows(2).enumerate() {
        assert_eq!(
            &second[cursor..cursor + chunk_z],
            &opening.recursive_response_digits()[chunk * chunk_z..(chunk + 1) * chunk_z]
        );
        cursor += chunk_z;
        let e = &e_digits[blocks[0] * 64 * levels..blocks[1] * 64 * levels];
        assert_eq!(&second[cursor..cursor + e.len()], e);
        cursor += e.len();
        t_start[chunk] = cursor;
        cursor += (blocks[1] - blocks[0]) * nr * nd * levels;
        let aligned = cursor.next_multiple_of(65536);
        assert!(second[cursor..aligned].iter().all(|&v| v == 0));
        cursor = aligned;
    }
    let high = |key: &[Field], data: &[i8], degree: usize| {
        let mut out = vec![field(0); degree];
        for (ring, a) in data.chunks_exact(degree).zip(key.chunks_exact(degree)) {
            for (j, &d) in ring.iter().enumerate().filter(|(_, d)| **d != 0) {
                let weight = if d < 0 {
                    field(0) - field(d.unsigned_abs() as u128)
                } else {
                    field(d as u128)
                };
                for k in 0..j {
                    out[k] += weight * a[degree + k - j];
                }
            }
        }
        out
    };
    let mut compressed: [Vec<Vec<i8>>; 2] = Default::default();
    let mut high_rows: [Vec<Vec<Field>>; 2] = Default::default();
    high_rows[1].push(
        (0..nd / 64)
            .flat_map(|rank| high(&public[rank * e_digits.len()..], &e_digits, 64))
            .collect(),
    );
    let mut payload: Vec<_> = (0..nd / 64)
        .flat_map(|row| product(&public[row * e_digits.len()..], &e_digits, 64))
        .collect();
    for degree in [32, 16] {
        let digits: Vec<_> = (0..128)
            .flat_map(|bit| {
                payload
                    .iter()
                    .map(move |&v| -(((field(0) - v).to_canonical_u128() >> bit & 1) as i8))
            })
            .collect();
        high_rows[1].push(high(public, &digits, degree));
        compressed[1].push(digits.clone());
        payload = product(public, &digits, degree);
    }
    assert_eq!(
        payload
            .iter()
            .flat_map(|v| v.to_canonical_u128().to_le_bytes())
            .collect::<Vec<_>>(),
        opening.successor_evaluation_commitment()
    );
    for (input, nd, nc, nr, ns, outer_ranks, bits, levels, commitment) in [
        (
            expected.as_slice(),
            nd,
            nc,
            nr,
            ns,
            1,
            bits,
            levels,
            opening.successor_commitment().to_vec(),
        ),
        (
            opening.recursive_witness(),
            64,
            1024,
            if variables == 13 { 8 } else { 5 },
            1,
            if variables == 13 { 2 } else { 1 },
            bits,
            levels,
            opening.recursive_commitment().to_vec(),
        ),
        (
            opening.trace_witness(),
            64,
            1024,
            if variables == 13 { 5 } else { 4 },
            1,
            if variables == 13 { 2 } else { 1 },
            if variables == 13 { 6 } else { 5 },
            if variables == 13 { 22 } else { 26 },
            opening.trace_commitment().to_vec(),
        ),
        (
            opening.third_witness(),
            64,
            512,
            if variables == 13 { 5 } else { 4 },
            1,
            2,
            6,
            22,
            raw_root.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ),
    ] {
        let first = input.len() == expected.len();
        let trace_source = input.len() == opening.recursive_witness().len();
        let t_start_trace =
            opening.trace_response_digits().len() + input.len().div_ceil(65536) * 64 * levels;
        let mut outer_high = Vec::new();
        let mut next_outer = Vec::new();
        let mut padded = input.to_vec();
        padded.resize(padded.len().next_multiple_of(ns * nc * nd), 0);
        let mut global_block = 0;
        for slice in padded.chunks_exact(padded.len() / ns) {
            let mut digits = Vec::new();
            for block in slice.chunks_exact(nc * nd) {
                for r in 0..nr {
                    let image = product(&public[r * nc * nd..], block, nd);
                    if first {
                        inner_source.extend_from_slice(&image);
                    }
                    let first = digits.len();
                    digits.resize(first + levels * nd, 0);
                    for (k, v) in image.into_iter().enumerate() {
                        let x = v.to_canonical_u128();
                        let mut v = if x > MODULUS / 2 {
                            -((MODULUS - x) as i128)
                        } else {
                            x as i128
                        };
                        for j in 0..levels {
                            let base = 1i128 << bits;
                            let digit = (v + base / 2).rem_euclid(base) - base / 2;
                            v = (v - digit) / base;
                            digits[first + j * nd + k] = digit as i8;
                        }
                    }
                }
                if first {
                    let chunk = ends.partition_point(|&start| start <= global_block) - 1;
                    let width = nr * levels * nd;
                    let offset = t_start[chunk] + (global_block - ends[chunk]) * width;
                    assert_eq!(
                        &second[offset..offset + width],
                        &digits[digits.len() - width..]
                    );
                }
                if trace_source {
                    let width = nr * levels * 64;
                    let start = t_start_trace + global_block * width;
                    assert_eq!(
                        &opening.trace_witness()[start..start + width],
                        &digits[digits.len() - width..]
                    );
                }
                global_block += 1;
            }
            for row in 0..outer_ranks {
                if first {
                    outer_high.extend(high(&public[row * digits.len()..], &digits, nd));
                }
                next_outer.extend(product(&public[row * digits.len()..], &digits, nd));
            }
        }
        if first {
            high_rows[0].push(outer_high);
        }
        for d in [32, 16]
            .into_iter()
            .take(if commitment.len() == 256 { 2 } else { 0 })
        {
            let bits: Vec<_> = (0..128)
                .flat_map(|j| {
                    next_outer
                        .iter()
                        .map(move |&v| -((((field(0) - v).to_canonical_u128() >> j) & 1) as i8))
                })
                .collect();
            if first {
                high_rows[0].push(high(public, &bits, d));
                compressed[0].push(bits.clone());
            }
            if trace_source {
                let body_end = t_start_trace + global_block * nr * levels * 64;
                let start = body_end
                    + if d == 32 {
                        0
                    } else {
                        128 * (outer_ranks * 64 + 64)
                    };
                assert_eq!(&opening.trace_witness()[start..start + bits.len()], bits);
            }
            next_outer = product(public, &bits, d);
        }
        let want: Vec<_> = next_outer
            .into_iter()
            .flat_map(|v| v.to_canonical_u128().to_le_bytes())
            .collect();
        assert_eq!(commitment.as_slice(), want);
    }
    let fold_high = |source: &[Field], ranks: usize, degree: usize, rank: usize| {
        let mut out = vec![field(0); degree];
        for (block, coin) in native.iter().enumerate() {
            for (&p, &v) in coin.positions.iter().zip(coin.coeffs.iter()) {
                let shift = p as usize * degree / 64;
                let weight = if v < 0 {
                    field(0) - field(v.unsigned_abs() as u128)
                } else {
                    field(v as u128)
                };
                for k in 0..shift {
                    out[k] += weight * source[(block * ranks + rank) * degree + degree + k - shift];
                }
            }
        }
        out
    };
    let response = opening.recursive_response_digits();
    let depth = chunk_z / (nd * nc);
    let mut unfolded = vec![0i32; nc * nd];
    for chunk in response.chunks_exact(chunk_z) {
        for (col, ring) in chunk.chunks_exact(depth * nd).enumerate() {
            for k in 0..nd {
                for j in 0..depth {
                    unfolded[col * nd + k] += i32::from(ring[j * nd + k]) << (j * bits);
                }
            }
        }
    }
    let check_r = |cursor: &mut usize, values: &[Field], degree: usize| {
        for row in values.chunks_exact(degree) {
            for (k, v) in row.iter().enumerate() {
                let x = v.to_canonical_u128();
                let mut x = if x > MODULUS / 2 {
                    -((MODULUS - x) as i128)
                } else {
                    x as i128
                };
                let radix = 1i128 << bits;
                for j in 0..levels {
                    let digit = (x + radix / 2).rem_euclid(radix) - radix / 2;
                    assert_eq!(second[*cursor + j * degree + k], digit as i8);
                    x = (x - digit) / radix;
                }
            }
            *cursor += levels * degree;
        }
    };
    check_r(&mut cursor, &fold_high(&eval_source, 1, 64, 0), 64);
    for rank in 0..nr {
        let mut q = fold_high(&inner_source, nr, nd, rank);
        for (col, ring) in unfolded.chunks_exact(nd).enumerate() {
            let key = &public[(rank * nc + col) * nd..];
            for (j, &z) in ring.iter().enumerate().filter(|(_, z)| **z != 0) {
                let weight = if z < 0 {
                    field(0) - field(z.unsigned_abs() as u128)
                } else {
                    field(z as u128)
                };
                for k in 0..j {
                    q[k] -= key[nd + k - j] * weight;
                }
            }
        }
        check_r(&mut cursor, &q, nd);
    }
    for stage in 0..3 {
        for (role, r) in high_rows.iter().enumerate() {
            let degree = match stage {
                0 => {
                    if role == 0 {
                        nd
                    } else {
                        64
                    }
                }
                1 => 32,
                _ => 16,
            };
            check_r(&mut cursor, &r[stage], degree);
        }
        if stage < 2 {
            for f in &compressed {
                let bytes = &f[stage];
                assert_eq!(&second[cursor..cursor + bytes.len()], bytes);
                cursor += bytes.len();
            }
        }
    }
    assert_eq!(second.len(), cursor.next_multiple_of(64));
    assert!(second[cursor..].iter().all(|&v| v == 0));
    if polynomials == 2 {
        assert!(key.commit(&[17; 1024]).is_err());
        assert_eq!(key.commit(&[16; 1024]).unwrap(), [0; 256]);
    }
}

#[test]
#[ignore = "GPU timing for one address in every 16-slot row"]
fn full_onehot_group_timings() {
    let gpu = Metal::new().unwrap();
    for (vars, p) in [(13, 2), (16, 47)] {
        let key = gpu.prepare_akita_root(vars, p, [31; 32]).unwrap();
        let addresses: Vec<_> = (0..p * (1 << (vars - 4)))
            .map(|i| ((i * 7 + (i >> 4)) % 16) as u8)
            .collect();
        let point: Vec<_> = (0..vars).map(|j| 145 + j as u128 * 31).collect();
        let mut commit = Vec::new();
        let mut opening = Vec::new();
        for _ in 0..6 {
            let root = key.commit_resident(&addresses).unwrap();
            commit.push(root.gpu_seconds.unwrap() * 1000.);
            opening.push(
                root.prepare_opening(&point, b"model/session")
                    .unwrap()
                    .gpu_seconds
                    * 1000.,
            );
        }
        commit[1..].sort_by(f64::total_cmp);
        opening[1..].sort_by(f64::total_cmp);
        eprintln!(
            "{p} polys x 2^{vars}: commit {:.3} ms, complete opening {:.3} ms",
            commit[3], opening[3]
        );
    }
}

include!("reference_descriptor.rs");

fn successor_layout(
    profile: akita_params::GroupCommitPhaseParams,
    terms: usize,
    variables: usize,
    polynomials: usize,
) -> akita_params::WitnessLayout {
    use akita_challenges::SparseChallengeConfig;
    use akita_params::{
        ChunkedWitnessCfg, CommitmentPayloadMode, CommittedGroupParams, CommittedSourceEncoding,
        GroupOpenPhaseParams, GroupOpeningPlan, OpenCommitMatrixParams, OpeningClaimsLayout,
        OpeningMethod, RelationQuotientPlan, RelationWitnessGeometry, RingRelationMode,
        SisMatrixRole, WitnessLayout,
    };
    let degree = if variables == 13 { 512 } else { 128 };
    let blocks = if variables == 13 { 8 } else { 2 };
    let mut d_key = profile.outer.matrix.sis_table_key();
    d_key.role = SisMatrixRole::Open;
    let d = OpenCommitMatrixParams::try_new_with_min_rank(
        d_key,
        polynomials * blocks * degree * 43 / 128,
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
    let claims = OpeningClaimsLayout::new(variables, polynomials).unwrap();
    let geometry = RelationWitnessGeometry::for_level(&params, &claims, 1).unwrap();
    let layout = WitnessLayout::new(
        &params,
        &claims,
        &geometry,
        8,
        RelationQuotientPlan::for_field_bits(&params, 128).unwrap(),
    )
    .unwrap();
    layout
}
