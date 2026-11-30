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
    let opening = committed.prepare_opening(&point).unwrap();
    assert!(committed
        .prepare_opening(&point[..point.len() - 1])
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
#[ignore = "Metal Akita root commitment timing"]
fn measure_akita_root() {
    let metal = Metal::new().unwrap();
    for (variables, columns) in [(13, 2), (16, 47)] {
        measure_root_profile(&metal, variables, columns);
    }
}

fn measure_root_profile(metal: &Metal, variables: usize, columns: usize) {
    let addresses: Vec<_> = (0..columns * (1 << (variables - 4)))
        .map(|i| ((i * 19 + i / 7) % 17) as u8)
        .collect();
    let start = std::time::Instant::now();
    let key = metal
        .prepare_akita_root(variables, columns, [17; 32])
        .unwrap();
    let setup = start.elapsed();
    let start = std::time::Instant::now();
    let verifier = akita_gpu_prover::AkitaVerifier::new(variables, columns, [17; 32]).unwrap();
    let verifier_setup = start.elapsed();
    let mut samples = Vec::new();
    let mut prepare = Vec::new();
    let mut fold = Vec::new();
    let mut totals = Vec::new();
    let mut verification = Vec::new();
    let point = vec![37; variables];
    for trial in 0..6 {
        let total = std::time::Instant::now();
        let root = key.commit_resident(&addresses).unwrap();
        let commit_time = total.elapsed();
        assert_ne!(root.payload(), [0; 256]);
        let start = std::time::Instant::now();
        let opening = root.prepare_opening(&point).unwrap();
        let prepare_time = start.elapsed();
        assert_ne!(opening.payload, [0; 256]);
        let start = std::time::Instant::now();
        let proof = opening.fold_native(b"root-fold-timing").unwrap();
        let fold_time = start.elapsed();
        let total_time = total.elapsed();
        let started = std::time::Instant::now();
        verifier
            .verify(
                akita_gpu_prover::AkitaOpening {
                    session: b"root-fold-timing",
                    commitment: &root.payload(),
                    point: &point,
                    values: &opening.values,
                },
                &proof.proof,
            )
            .unwrap();
        let verification_time = started.elapsed();
        assert!(proof.resident_bytes() > 0);
        if trial == 0 {
            eprintln!(
                "{variables} vars, {columns} cols: setup={setup:?}, verifier setup={verifier_setup:?}, proof={} B, retained={} B",
                proof.proof.len(),
                proof.resident_bytes()
            );
        } else {
            fold.push(fold_time);
            samples.push(commit_time);
            prepare.push(prepare_time);
            totals.push(total_time);
            verification.push(verification_time);
        }
    }
    for (name, mut series) in [
        ("commit", samples),
        ("H", prepare),
        ("recursive folds and terminal opening", fold),
        ("total", totals),
        ("independent CPU verification", verification),
    ] {
        series.sort_unstable();
        eprintln!(
            "{columns} cols, {name}: median={:?}, samples={series:?}",
            series[2]
        );
    }
}

#[test]
#[ignore = "requires the public Qwen3-0.6B BF16 checkpoint"]
fn measure_qwen3_forward() {
    let path =
        std::env::var_os("QWEN3_CHECKPOINT").expect("set QWEN3_CHECKPOINT to model.safetensors");
    let path = std::path::Path::new(&path);
    let metal = Metal::new().unwrap();
    let start = std::time::Instant::now();
    let model = akita_gpu_prover::Qwen3::load(&metal, path).unwrap();
    let load = start.elapsed();
    let tokens = std::fs::read_to_string(
        std::env::var_os("QWEN3_TOKENS")
            .expect("set QWEN3_TOKENS to a whitespace-delimited token file"),
    )
    .unwrap()
    .split_whitespace()
    .map(|token| token.parse::<u32>().unwrap())
    .collect::<Vec<_>>();
    let lengths: Vec<_> = [8, 32, 128, 512, 1024]
        .into_iter()
        .filter(|&n| n <= tokens.len())
        .collect();
    for n in lengths {
        let mut times = Vec::new();
        let mut replays = Vec::new();
        for trial in 0..4 {
            let start = std::time::Instant::now();
            let trace = model.trace(&tokens[..n], &[n as u32 - 1]).unwrap();
            let elapsed = start.elapsed();
            assert_eq!(trace.selected.len(), 1);
            assert!(trace.selected[0] < 151936);
            let start = std::time::Instant::now();
            for layer in (0..28).rev() {
                model.replay_layer(&trace, layer, n as u32 - 1).unwrap();
            }
            let replay = start.elapsed();
            if trial == 0 {
                eprintln!(
                    "checkpoint load={load:?}, n={n}, token={}, residual bytes={}",
                    trace.selected[0],
                    trace.residual_bytes()
                );
            } else {
                times.push(elapsed);
                replays.push(replay);
            }
        }
        times.sort_unstable();
        replays.sort_unstable();
        eprintln!("n={n}: forward median={:?}, samples={times:?}", times[1]);
        eprintln!(
            "n={n}: 28-layer replay median={:?}, samples={replays:?}",
            replays[1]
        );
    }
}
