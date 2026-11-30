#![cfg(target_os = "macos")]
use akita_gpu_prover::{verify_segment, Metal, Segment, MODULUS};

// Golden transcript vectors use independent integer arithmetic and hashlib's
// SHAKE256. They cover one round and both unbound and multi-group reductions.
#[test]
fn jointly_reduces_products_and_matches_independent_transcript() {
    let metal = Metal::new().unwrap();
    check(
        &metal,
        1,
        1,
        594,
        &[[340282366920938463463374607427473265434, 663]],
        &[[
            151005707745022583951131181540693287495,
            66591169004668585373258234542647657991,
        ]],
    );
    check(
        &metal,
        5,
        3,
        340282366920938463463374607427473222695,
        &[
            [36452, 340282366920938463463374607427473259360],
            [
                274544688282533079005783021671489115932,
                183085715459331158796297504802583743383,
            ],
            [
                296833692022775698838042062326584901441,
                62984845655157865145809186905806692180,
            ],
            [
                318590696186959147839628112780308484184,
                284877662157716664575313568223315949153,
            ],
            [
                21099653142781188299682627431384026583,
                4111903075388123865683403950784239152,
            ],
        ],
        &[
            [
                235522728057412219312725739452363195750,
                307856481607475625849512363800001968525,
            ],
            [
                31324370092405344322825513378447085942,
                99588295208808572403414617793660760894,
            ],
            [
                16564111191852240435661988221093656977,
                87856203945996030724624597708045048091,
            ],
        ],
    );
    check(
        &metal,
        10,
        4,
        340282366920938463463374607427452757053,
        &[
            [53054414, 340282366920938463463374607427414132483],
            [
                331410544624746575592967646487670240067,
                100893528569643577288037232218187551877,
            ],
            [
                222530639843645190816716910826088059159,
                280022538674410100650088165360712291372,
            ],
            [
                43862497248132590922090893406301209661,
                90366285676562619087302905006888777482,
            ],
            [
                97091798105954946500056030945966820192,
                302104541843557882777175969029302435411,
            ],
            [
                329310556814950826288722308562538353301,
                220334251380970725436874289520335349752,
            ],
            [
                273607958289029246988456911774377302410,
                161756506395507267324863659406378910108,
            ],
            [
                7527703547221816761392850093911125229,
                82019907468944228362559340612800145262,
            ],
            [
                104950085531736752020195562042942388001,
                186153170602629879068742413225842840080,
            ],
            [
                191177797860512165614920728417261376693,
                301493379341715521355118415748057479100,
            ],
        ],
        &[
            [
                322252158040784729310612397211016509788,
                188919435650025950050186745258822002934,
            ],
            [
                222923979064454036649764252326428037322,
                41510383786679531001260615044750217591,
            ],
            [
                200047642715614615639453670100666233701,
                236018240445513865164727148469001572902,
            ],
            [
                71916944649583033203463002722709771738,
                139114501512104207177837602309908403242,
            ],
        ],
    );
}
fn check(
    metal: &Metal,
    bits: usize,
    terms: usize,
    claim: u128,
    messages: &[[u128; 2]],
    evaluations: &[[u128; 2]],
) {
    let tokens = 1 << bits;
    let left: Vec<_> = (0..terms)
        .flat_map(|k| (0..tokens).map(move |i| ((i * 13 + k * 3) % 23) as i32 - 11))
        .collect();
    let right: Vec<_> = (0..terms)
        .flat_map(|k| (0..tokens).map(move |i| ((i * 17 + k * 7) % 37) as i32 - 18))
        .collect();
    let anchor: Vec<_> = (0..bits)
        .map(|j| [0, 1, MODULUS - 9, 7, 2][j % 5])
        .collect();
    let scales: Vec<_> = (0..terms)
        .map(|k| if k % 2 == 0 { 3 } else { MODULUS - 4 })
        .collect();
    let mut segment = Segment {
        statement_digest: [43; 32],
        anchor: &anchor,
        coefficients: &scales,
        left: &left,
        right: &right,
        claim,
    };
    let proof = metal.reduce(&segment).unwrap();
    assert_eq!(proof.coefficients, messages);
    assert_eq!(proof.evaluations, evaluations);
    let mut wire = Vec::new();
    proof.write(&mut wire).unwrap();
    type F = akita_config::proof_optimized::fp128::Field;
    let scalar = |value| unsafe { F::from_canonical_u128(value) };
    let fold = |array: &[i32], point: &[u128]| {
        let mut values: Vec<_> = array
            .iter()
            .map(|&v| {
                scalar(if v < 0 {
                    MODULUS - (-v as i64) as u128
                } else {
                    v as u128
                })
            })
            .collect();
        for &r in point {
            let half = values.len() / 2;
            for i in 0..half {
                values[i] = values[i] + scalar(r) * (values[i + half] - values[i]);
            }
            values.truncate(half);
        }
        values[0].to_canonical_u128()
    };
    let authentic = |point: &[u128], claimed: &[[u128; 2]]| {
        claimed
            .iter()
            .zip(left.chunks_exact(tokens).zip(right.chunks_exact(tokens)))
            .all(|(pair, (a, b))| *pair == [fold(a, point), fold(b, point)])
    };
    let statement = segment.statement();
    verify_segment(statement, &wire, authentic).unwrap();
    assert!(verify_segment(statement, &wire, |_, _| false).is_err());
    assert!(verify_segment(statement, &wire[..wire.len() - 1], authentic).is_err());
    let last = wire.len() - 16;
    wire[last..].copy_from_slice(&MODULUS.to_le_bytes());
    assert!(verify_segment(statement, &wire, authentic).is_err());
    wire[last..].copy_from_slice(&evaluations[terms - 1][1].to_le_bytes());
    wire[0] ^= 1;
    assert!(verify_segment(statement, &wire, authentic).is_err());
    wire[0] ^= 1;
    wire.push(0);
    assert!(verify_segment(statement, &wire, authentic).is_err());
    segment.claim = (segment.claim + 1) % MODULUS;
    assert!(metal.reduce(&segment).is_err());
}
#[test]
#[ignore = "Metal segment timing"]
fn measure_segment() {
    let metal = Metal::new().unwrap();
    let (bits, terms) = (14, 16);
    let tokens = 1usize << bits;
    let left = vec![2; tokens * terms];
    let right = vec![3; tokens * terms];
    let anchor = vec![5; bits];
    let weights = vec![1; terms];
    let segment = Segment {
        statement_digest: [43; 32],
        anchor: &anchor,
        coefficients: &weights,
        left: &left,
        right: &right,
        claim: 6 * terms as u128,
    };
    let mut samples = Vec::new();
    for trial in 0..6 {
        let proof = metal.reduce(&segment).unwrap();
        if trial != 0 {
            samples.push(proof.elapsed);
        }
        assert_eq!(proof.evaluations, vec![[2, 3]; terms]);
    }
    samples.sort_unstable();
    eprintln!(
        "segment wall median: {:?}, samples: {:?}",
        samples[2], samples
    );
    let proof = metal.reduce(&segment).unwrap();
    let mut bytes = Vec::new();
    proof.write(&mut bytes).unwrap();
    let mut times = Vec::new();
    for i in 0..6 {
        let start = std::time::Instant::now();
        verify_segment(segment.statement(), &bytes, |_, values| {
            values.iter().all(|p| *p == [2, 3])
        })
        .unwrap();
        if i != 0 {
            times.push(start.elapsed());
        }
    }
    times.sort_unstable();
    eprintln!("segment verifier wall median: {:?}", times[2]);
}

#[test]
fn output_head_matches_exact_signed_scores_and_stable_ties() {
    use akita_gpu_prover::OutputHead;
    let metal = Metal::new().unwrap();
    let (width, vocabulary) = (39, 131);
    let hidden = [vec![i32::MAX; width], vec![i32::MIN; width], vec![0; width]].concat();
    let mut weights = vec![0; width * vocabulary];
    weights[31 * width..32 * width].fill(i32::MAX);
    weights[100 * width..101 * width].fill(i32::MAX);
    weights[130 * width..131 * width].fill(i32::MIN);
    let check = |hidden: &[i32], weights: &[i32], fraction| {
        let expected: Vec<_> = hidden
            .chunks_exact(width)
            .map(|row| {
                weights
                    .chunks_exact(width)
                    .enumerate()
                    .max_by_key(|(i, w)| {
                        let score: i128 = row
                            .iter()
                            .zip(*w)
                            .map(|(&a, &b)| i128::from(a) * i128::from(b))
                            .sum();
                        (score >> fraction, std::cmp::Reverse(*i))
                    })
                    .unwrap()
                    .0 as u32
            })
            .collect();
        assert_eq!(
            metal
                .greedy(OutputHead {
                    hidden,
                    weights,
                    width,
                    fraction
                })
                .unwrap(),
            expected
        );
    };
    check(&hidden, &weights, 30);
    weights.fill(0);
    weights[width] = 7;
    weights[0] = 4;
    let mut hidden = vec![0; width];
    hidden[0] = 1;
    check(&hidden, &weights, 2);
}

#[test]
#[ignore = "Metal output-head timing"]
fn measure_output_head() {
    use akita_gpu_prover::OutputHead;
    let metal = Metal::new().unwrap();
    let width = 256;
    let hidden = vec![2; 4 * width];
    let mut weights = vec![-3; 32768 * width];
    weights[12000 * width..12001 * width].fill(4);
    let mut times = Vec::new();
    for trial in 0..6 {
        let start = std::time::Instant::now();
        assert_eq!(
            metal
                .greedy(OutputHead {
                    hidden: &hidden,
                    weights: &weights,
                    width,
                    fraction: 2
                })
                .unwrap(),
            [12000; 4]
        );
        if trial != 0 {
            times.push(start.elapsed());
        }
    }
    times.sort_unstable();
    eprintln!("output head wall median: {:?}", times[2]);
}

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
