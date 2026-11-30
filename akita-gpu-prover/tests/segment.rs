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
            .max(opening_fields),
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
        outer.extend(product(public, &all, 128));
    }
    let compress = |mut values: Vec<Field>| {
        for degree in [32, 16] {
            let mut digits = Vec::with_capacity(values.len() * 128);
            for bit in 0..128 {
                digits.extend(
                    values
                        .iter()
                        .map(|&f| -((((field(0) - f).to_canonical_u128() >> bit) & 1) as i8)),
                );
            }
            values = product(public, &digits, degree);
        }
        values
            .into_iter()
            .flat_map(|x| x.to_canonical_u128().to_le_bytes())
            .collect::<Vec<_>>()
    };
    let want = compress(outer);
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

    let mut proof = opening.payload.to_vec();
    let mut nonce = opening.mix_nonce;
    while nonce >= 128 {
        proof.push(nonce as u8 | 128);
        nonce >>= 7;
    }
    proof.push(nonce as u8);
    proof.push(0);
    if polynomials > 2 {
        let mut nonce = opening.fold_work;
        while nonce >= 128 {
            proof.push(nonce as u8 | 128);
            nonce >>= 7;
        }
        proof.push(nonce as u8);
    }
    let site = ProtocolSiteId::default();
    let mut verifier = new_verifier_channel(b"model/session", &proof);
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
    for block in positions.chunks_exact(degree * columns / 16) {
        let mut partial = vec![field(0); degree];
        for (position, addresses) in block.chunks_exact(degree / 16).enumerate() {
            for (index, &address) in addresses
                .iter()
                .enumerate()
                .filter(|(_, address)| **address < 16)
            {
                partial[16 * index + address as usize] += position_weights[position];
            }
        }
        for ring in partial.as_chunks::<128>().0 {
            e.extend(digit_ring(ring).into_iter().flatten());
        }
    }
    assert_eq!(
        opening.payload.as_slice(),
        compress(product(public, &e, 128))
    );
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
            "{p} polys x 2^{vars}: commit {:.3} ms, opening preparation {:.3} ms",
            commit[3], opening[3]
        );
    }
}

include!("reference_descriptor.rs");
