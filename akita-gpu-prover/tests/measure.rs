#![cfg(target_os = "macos")]

use akita_gpu_prover::{Gpu, GpuMetrics, Sumcheck, Term, F};
use jolt_field::{One, Ring};
use jolt_sumcheck::{prove_single, verify_single, ProveRounds, SingleFormat, SingleInstance};
use jolt_transcript::{protocol_tag, prover_transcript, verifier_transcript, Keccak};
use std::{fs, time::Instant};

fn field(i: usize) -> F {
    F::from_u128((i as u128 + 1).wrapping_mul(0x913745890fd3213456789abcdefu128))
}
fn equality(point: &[F], index: usize) -> F {
    point
        .iter()
        .enumerate()
        .map(|(j, &r)| {
            if index & (1 << j) == 0 {
                F::one() - r
            } else {
                r
            }
        })
        .product()
}
#[derive(Clone)]
struct Sample {
    wall: f64,
    prepare: f64,
    metrics: GpuMetrics,
    bytes: usize,
    proof_bytes: usize,
}
fn row(csv: &mut String, name: &str, n: usize, mut samples: Vec<Sample>) {
    samples.sort_by(|a, b| a.wall.total_cmp(&b.wall));
    let m = &samples[samples.len() / 2];
    let line = format!(
        "{name},{n},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{}\n",
        m.wall * 1000.,
        m.prepare * 1000.,
        m.metrics.gpu_seconds * 1000.,
        m.metrics.submit_wait_seconds * 1000.,
        m.metrics.submissions,
        m.metrics.dispatches,
        m.metrics.host_inspected_bytes,
        m.bytes,
        m.proof_bytes
    );
    print!("{line}");
    csv.push_str(&line);
}

/// Component measurements, never a claim about full PCS or model proving time.
#[test]
#[ignore = "explicit component benchmark on the local Metal device"]
fn measure_components() {
    let directory = std::env::var("AKITA_GPU_MEASURE_DIR").expect("set AKITA_GPU_MEASURE_DIR");
    fs::create_dir_all(&directory).unwrap();
    let start = Instant::now();
    let gpu = Gpu::new().unwrap();
    let init = start.elapsed().as_secs_f64();
    eprintln!(
        "device={} initialize_ms={:.3} repetitions=3 median_by_wall=true",
        gpu.name(),
        init * 1000.
    );
    let mut csv=String::from("case,elements,wall_ms,source_prepare_ms,gpu_ms,submit_wait_ms,submissions,dispatches,host_inspected_bytes,source_bytes,payload_bytes\n");
    for log in [14usize, 18, 20] {
        let n = 1 << log;
        let digits: Vec<_> = (0..n).map(|i| (i % 8) as i8 - 4).collect();
        let dense: Vec<_> = digits.iter().map(|&d| F::from_i64(i64::from(d))).collect();
        let point: Vec<_> = (0..log).map(field).collect();
        let sum = (0..8)
            .map(|i| F::from_i64(i as i64 - 4) * equality(&point[..3], i))
            .sum::<F>();
        let addresses: Vec<_> = (0..n / 16).map(|i| ((i * 13 + 7) % 16) as u8).collect();
        for (name, mode, use_gram) in [
            ("field_direct", 0, false),
            ("field_gram3", 0, true),
            ("digits_direct", 1, false),
            ("digits_gram3", 1, true),
            ("onehot_direct", 2, false),
            ("onehot_gram3", 2, true),
        ] {
            let mut samples = Vec::new();
            for repetition in 0..4 {
                gpu.reset_metrics();
                let start = Instant::now();
                let source = match mode {
                    0 => gpu.fields(&dense),
                    1 => gpu.digits(&digits),
                    _ => gpu.one_hot(&addresses),
                }
                .unwrap();
                let bytes = source.allocated_bytes();
                let columns = if mode == 2 {
                    vec![source.clone()]
                } else {
                    vec![source, gpu.equality(&point).unwrap()]
                };
                let prepare = start.elapsed().as_secs_f64();
                let terms =
                    vec![Term::new(F::one(), if mode == 2 { &[0, 0] } else { &[0, 1] }).unwrap()];
                let mut kernel = Sumcheck::new(&gpu, columns, terms).unwrap();
                if use_gram {
                    kernel.prepare_gram(3).unwrap();
                }
                let instance = SingleInstance {
                    input_claim: if mode == 2 {
                        F::from_u64((n / 16) as u64)
                    } else {
                        sum
                    },
                    rounds: kernel.num_rounds(),
                    degree: kernel.degree(),
                    format: SingleFormat::Compressed,
                };
                let tag = protocol_tag(b"akita-gpu-component-bench/v1");
                let statement = [31u8; 32];
                let mut transcript = prover_transcript::<Keccak>(&tag, &statement);
                let (proof, reduced) =
                    prove_single(&mut kernel, &instance, &mut transcript).unwrap();
                assert_eq!(kernel.terminal_expression().unwrap(), reduced.output_claim);
                let wall = start.elapsed().as_secs_f64();
                let metrics = gpu.metrics();
                let narg = transcript.narg_string();
                let mut verifier = verifier_transcript::<Keccak>(&tag, &statement, narg);
                assert_eq!(
                    verify_single(&instance, &proof, &mut verifier).unwrap(),
                    reduced
                );
                if repetition != 0 {
                    samples.push(Sample {
                        wall,
                        prepare,
                        metrics,
                        bytes,
                        proof_bytes: proof.rounds.iter().map(|r| r.len() * 16).sum::<usize>()
                            + proof.pow_nonces.len() * 8,
                    });
                }
            }
            row(&mut csv, name, n, samples);
        }
    }
    for columns in [8usize, 32, 128] {
        let (degree, rows) = (512, 4);
        let matrix: Vec<_> = (0..rows * columns * degree).map(field).collect();
        gpu.reset_metrics();
        let start = Instant::now();
        let key = gpu.ring_key(&matrix, rows, columns, degree).unwrap();
        let setup_wall = start.elapsed().as_secs_f64();
        row(
            &mut csv,
            "public_key_prepare",
            matrix.len(),
            vec![Sample {
                wall: setup_wall,
                prepare: setup_wall,
                metrics: gpu.metrics(),
                bytes: matrix.len() * 16,
                proof_bytes: 0,
            }],
        );
        let digits: Vec<_> = (0..columns * degree)
            .map(|i| ((i * 17) % 128) as i8 - 64)
            .collect();
        let mut samples = Vec::new();
        for repetition in 0..4 {
            gpu.reset_metrics();
            let start = Instant::now();
            let source = gpu.digits(&digits).unwrap();
            let prepare = start.elapsed().as_secs_f64();
            let committed = gpu.inner_commit(&key, &source).unwrap();
            let public = gpu.public_values(&committed).unwrap();
            assert_eq!(public.len(), rows * degree);
            let wall = start.elapsed().as_secs_f64();
            if repetition != 0 {
                samples.push(Sample {
                    wall,
                    prepare,
                    metrics: gpu.metrics(),
                    bytes: source.allocated_bytes(),
                    proof_bytes: public.len() * 16,
                });
            }
        }
        row(&mut csv, "inner_commit", columns * degree, samples);
    }
    fs::write(format!("{directory}/components.csv"), csv).unwrap();
    fs::write(format!("{directory}/metadata.txt"),format!("device={}\ninitialize_ms={:.6}\nrepetitions=3\nstatistic=median by wall time\nfull_akita_opening=false\n",gpu.name(),init*1000.)).unwrap();
}

#[test]
#[ignore = "explicit model arithmetic benchmark; not a complete model proof"]
fn measure_model_arithmetic() {
    use akita_gpu_prover::{Affine, MlpWeights};
    let directory = std::env::var("AKITA_GPU_MEASURE_DIR").expect("set AKITA_GPU_MEASURE_DIR");
    fs::create_dir_all(&directory).unwrap();
    let gpu = Gpu::new().unwrap();
    // Public Qwen3-0.6B widths, synthetic weights. No claim of inference quality
    // or full-model performance follows from this component measurement.
    let (width, hidden, bits) = (1024, 3072, 16);
    let weights = |out: usize, inner: usize, seed: usize| Affine {
        weights: gpu
            .integers(
                &(0..out * inner)
                    .map(|i| (((i * seed + 19) % 255) as i32) - 127)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        bias: gpu.integers(&vec![0; out]).unwrap(),
    };
    let model = MlpWeights {
        up: weights(hidden, width, 13),
        gate: Some(weights(hidden, width, 17)),
        down: weights(width, hidden, 23),
        table: gpu.integers(&vec![0; 2048]).unwrap(),
        lower: -1024,
    };
    let mut csv=String::from("case,elements,wall_ms,source_prepare_ms,gpu_ms,submit_wait_ms,submissions,dispatches,host_inspected_bytes,source_bytes,payload_bytes\n");
    for rows in [64usize, 256] {
        let input = gpu
            .integers(
                &(0..rows * width)
                    .map(|i| ((i * 97 % 131071) as i32) - 65535)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut samples = vec![];
        for repetition in 0..4 {
            gpu.reset_metrics();
            let start = Instant::now();
            let trace = gpu.mlp(&input, rows, bits, &model).unwrap();
            let wall = start.elapsed().as_secs_f64();
            if repetition != 0 {
                samples.push(Sample {
                    wall,
                    prepare: 0.,
                    metrics: gpu.metrics(),
                    bytes: input.allocated_bytes(),
                    proof_bytes: 0,
                });
            }
            drop(trace);
        }
        row(&mut csv, "gated_mlp_forward", rows, samples);
        let trace = gpu.mlp(&input, rows, bits, &model).unwrap();
        let point: Vec<_> = (0..(rows * width).ilog2())
            .map(|i| field(i as usize + 701))
            .collect();
        let claim = gpu
            .public_values(&gpu.contract(&trace.output.output, 1, &point).unwrap())
            .unwrap()[0];
        let mut samples = vec![];
        for repetition in 0..4 {
            gpu.reset_metrics();
            let start = Instant::now();
            let product = trace.product.as_ref().unwrap();
            let mut prepared = gpu
                .projection_sumcheck(
                    &product.output,
                    &model.down.weights,
                    &model.down.bias,
                    &trace.output,
                    &point,
                    claim,
                )
                .unwrap();
            let prepare = start.elapsed().as_secs_f64();
            let instance = SingleInstance {
                input_claim: prepared.claim,
                rounds: prepared.kernel.num_rounds(),
                degree: 2,
                format: SingleFormat::Compressed,
            };
            let tag = protocol_tag(b"model-projection-component");
            let statement = [61u8; 32];
            let mut prover = prover_transcript::<Keccak>(&tag, &statement);
            let (proof, result) =
                prove_single(&mut prepared.kernel, &instance, &mut prover).unwrap();
            assert_eq!(
                prepared.kernel.terminal_expression().unwrap(),
                result.output_claim
            );
            let wall = start.elapsed().as_secs_f64();
            if repetition != 0 {
                samples.push(Sample {
                    wall,
                    prepare,
                    metrics: gpu.metrics(),
                    bytes: product.output.allocated_bytes(),
                    proof_bytes: proof.rounds.iter().map(|r| r.len() * 16).sum::<usize>()
                        + proof.pow_nonces.len() * 8,
                });
            }
        }
        row(&mut csv, "down_projection_reverse", rows, samples);
        gpu.reset_metrics();
        let start = Instant::now();
        let range = gpu
            .range_onehot(
                &gpu.pad(&trace.output.output, rows, width).unwrap(),
                32,
                true,
            )
            .unwrap();
        row(
            &mut csv,
            "output_range_addresses",
            rows,
            vec![Sample {
                wall: start.elapsed().as_secs_f64(),
                prepare: 0.,
                metrics: gpu.metrics(),
                bytes: range.onehot.allocated_bytes(),
                proof_bytes: 0,
            }],
        );
    }
    fs::write(format!("{directory}/model-arithmetic.csv"), csv).unwrap();
}

#[test]
#[ignore = "explicit batched commitment measurement on the local Metal device"]
fn measure_commit_batches() {
    let directory = std::env::var("AKITA_GPU_MEASURE_DIR").expect("set AKITA_GPU_MEASURE_DIR");
    fs::create_dir_all(&directory).unwrap();
    let gpu = Gpu::new().unwrap();
    let (degree, rows, columns) = (512, 4, 128);
    let matrix: Vec<_> = (0..rows * columns * degree).map(field).collect();
    let key = gpu.ring_key(&matrix, rows, columns, degree).unwrap();
    let mut csv=String::from("case,elements,wall_ms,source_prepare_ms,gpu_ms,submit_wait_ms,submissions,dispatches,host_inspected_bytes,source_bytes,payload_bytes\n");
    for blocks in [1usize, 4, 16, 64] {
        for hot in [false, true] {
            let n = blocks * columns * degree;
            let mut samples = vec![];
            for repetition in 0..4 {
                gpu.reset_metrics();
                let start = Instant::now();
                let source = if hot {
                    gpu.one_hot(&(0..n / 16).map(|i| (i % 16) as u8).collect::<Vec<_>>())
                } else {
                    gpu.digits(&(0..n).map(|i| (i % 128) as i8 - 64).collect::<Vec<_>>())
                }
                .unwrap();
                let prepare = start.elapsed().as_secs_f64();
                let root = gpu.inner_commit(&key, &source).unwrap();
                let public = gpu.public_values(&root).unwrap();
                let wall = start.elapsed().as_secs_f64();
                if repetition != 0 {
                    samples.push(Sample {
                        wall,
                        prepare,
                        metrics: gpu.metrics(),
                        bytes: source.allocated_bytes(),
                        proof_bytes: public.len() * 16,
                    });
                }
            }
            row(
                &mut csv,
                if hot {
                    "onehot_inner_commit"
                } else {
                    "digit_inner_commit"
                },
                n,
                samples,
            );
        }
    }
    fs::write(format!("{directory}/commit-batches.csv"), csv).unwrap();
}

#[test]
#[ignore = "explicit GPU source-opening and response preparation component measurement"]
fn measure_opening_preparation() {
    use akita_challenges::SparseChallenge;
    use akita_gpu_prover::{OpeningParameters, ResponseParameters};
    let directory = std::env::var("AKITA_GPU_MEASURE_DIR").expect("set AKITA_GPU_MEASURE_DIR");
    fs::create_dir_all(&directory).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut csv=String::from("case,elements,wall_ms,source_prepare_ms,gpu_ms,submit_wait_ms,submissions,dispatches,host_inspected_bytes,source_bytes,retained_result_bytes\n");
    let (degree, positions) = (512, 128);
    for log in [18, 20] {
        let n = 1usize << log;
        let blocks = n / (degree * positions);
        let source = gpu
            .one_hot(
                &(0..n / 16)
                    .map(|i| ((i * 11 + 7) % 17) as u8)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let point: Vec<_> = (0..log).map(field).collect();
        let challenges: Vec<_> = (0..blocks)
            .map(|b| SparseChallenge {
                positions: vec![0, (b + 1) as u32, 511].into(),
                coeffs: vec![1, -2, 1].into(),
            })
            .collect();
        for response in [false, true] {
            let mut samples = vec![];
            for repetition in 0..4 {
                gpu.reset_metrics();
                let start = Instant::now();
                let bytes = if response {
                    let trace = gpu
                        .fold_response(
                            &source,
                            &challenges,
                            ResponseParameters {
                                opening: OpeningParameters {
                                    degree,
                                    positions,
                                    bits: 4,
                                    depth: 8,
                                },
                                coefficient_cap: (4 * blocks) as u64,
                                norm_cap: (degree * positions) as u128
                                    * (4 * blocks) as u128
                                    * (4 * blocks) as u128,
                            },
                        )
                        .unwrap();
                    std::hint::black_box(trace.norm);
                    trace.values.allocated_bytes() + trace.digits.allocated_bytes()
                } else {
                    let trace = gpu
                        .prepare_opening(
                            &source,
                            &point,
                            OpeningParameters {
                                degree,
                                positions,
                                bits: 4,
                                depth: 33,
                            },
                            degree,
                        )
                        .unwrap();
                    std::hint::black_box(trace.evaluation);
                    trace.rows.allocated_bytes()
                        + trace.folded.allocated_bytes()
                        + trace.digits.allocated_bytes()
                };
                let wall = start.elapsed().as_secs_f64();
                if repetition != 0 {
                    samples.push(Sample {
                        wall,
                        prepare: 0.,
                        metrics: gpu.metrics(),
                        bytes: source.allocated_bytes(),
                        proof_bytes: bytes,
                    });
                }
            }
            row(
                &mut csv,
                if response {
                    "onehot_response_preparation"
                } else {
                    "onehot_opening_preparation"
                },
                n,
                samples,
            );
        }
    }
    fs::write(format!("{directory}/opening-preparation.csv"), csv).unwrap();
}

#[test]
#[ignore = "explicit admitted root-commitment benchmark on the local Metal device"]
fn measure_admitted_root() {
    let directory = std::env::var("AKITA_GPU_MEASURE_DIR").expect("set AKITA_GPU_MEASURE_DIR");
    fs::create_dir_all(&directory).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut csv = String::from("case,elements,wall_ms,public_keys_ms,gpu_ms,submit_wait_ms,submissions,dispatches,host_inspected_bytes,source_bytes,retained_result_bytes\n");
    for variables in [16, 20] {
        let n = 1 << variables;
        let plan = akita_gpu_prover::AkitaPlan::standard(variables, 1).unwrap();
        let start = Instant::now();
        let keys = gpu.commitment_keys(&plan, 0).unwrap();
        let setup = start.elapsed().as_secs_f64();
        let source = gpu
            .one_hot(
                &(0..n / 16)
                    .map(|i| ((i * 13 + 7) % 16) as u8)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut samples = Vec::new();
        for repetition in 0..4 {
            gpu.reset_metrics();
            let start = Instant::now();
            let root = gpu.commit_witness(&keys, &source).unwrap();
            let wall = start.elapsed().as_secs_f64();
            let bytes = root.images.allocated_bytes()
                + root.digits.allocated_bytes()
                + root.outer.root.allocated_bytes()
                + root.outer.input.allocated_bytes()
                + root
                    .compression
                    .as_ref()
                    .unwrap()
                    .terminal
                    .allocated_bytes()
                + root
                    .compression
                    .as_ref()
                    .unwrap()
                    .stages
                    .iter()
                    .map(|s| {
                        s.digits.allocated_bytes()
                            + s.quotient.as_ref().map_or(0, |q| q.allocated_bytes())
                    })
                    .sum::<usize>();
            std::hint::black_box(root);
            if repetition > 0 {
                samples.push(Sample {
                    wall,
                    prepare: setup,
                    metrics: gpu.metrics(),
                    bytes: source.allocated_bytes(),
                    proof_bytes: bytes,
                });
            }
        }
        row(&mut csv, "native_k16_w8r2_root", n, samples);
    }
    fs::write(format!("{directory}/admitted-root.csv"), csv).unwrap();
}

#[test]
#[ignore = "explicit native witness-construction benchmark, not a complete PCS proof"]
fn measure_recursive_witness() {
    use akita_challenges::{FoldDraw, ProverFoldDraw};
    use akita_gpu_prover::{GroupMaterial, GroupOpening, OpeningParameters, ResponseParameters};
    let directory = std::env::var("AKITA_GPU_MEASURE_DIR").expect("set AKITA_GPU_MEASURE_DIR");
    fs::create_dir_all(&directory).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut csv = String::from("elements,total_ms,group_ms,quotients_ms,assembly_ms,next_commit_ms,gpu_ms,submit_wait_ms,host_inspected_bytes,next_source_bytes,public_keys_ms\n");
    for variables in [16, 20] {
        let public = akita_gpu_prover::AkitaPlan::standard(variables, 1).unwrap();
        let lp = &public.schedule().root.params;
        let group = lp.final_group();
        let plan = public.relation_plan(0).unwrap();
        let n = 1 << variables;
        let start = Instant::now();
        let initial = gpu.commitment_keys(&public, 0).unwrap();
        let group_keys = gpu
            .group_relation_keys(&group, public.descriptor())
            .unwrap();
        let fold_keys = gpu
            .fold_relation_keys(lp, &plan, public.descriptor())
            .unwrap();
        let next_keys = gpu.commitment_keys(&public, 1).unwrap();
        let setup_ms = start.elapsed().as_secs_f64() * 1000.;
        let source = gpu
            .one_hot(
                &(0..n / 16)
                    .map(|i| ((i * 13 + 7) % 16) as u8)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let committed = gpu.commit_witness(&initial, &source).unwrap();
        let mut channel =
            akita_transcript::new_prover_channel(b"metal-witness-component-benchmark");
        let challenges = ProverFoldDraw::new(&mut channel, 0, 0)
            .draw_fold_challenges(
                &group.fold_challenge_family().unwrap(),
                group.num_live_blocks(),
                1,
            )
            .unwrap()
            .expect("native challenge stream exhausted");
        let point: Vec<_> = (0..variables).map(field).collect();
        let mut samples = Vec::new();
        for repetition in 0..4 {
            gpu.reset_metrics();
            let start = Instant::now();
            let witness = gpu
                .prepare_group(GroupOpening {
                    fold: lp,
                    plan: &plan,
                    group: 0,
                    source: &source,
                    point: &point,
                    challenges: &challenges,
                    response: ResponseParameters {
                        opening: OpeningParameters {
                            degree: lp.d_a(),
                            positions: group.num_positions_per_block(),
                            bits: group.log_basis_open(),
                            depth: group.num_digits_fold(),
                        },
                        coefficient_cap: 1 << 40,
                        norm_cap: u128::MAX,
                    },
                })
                .unwrap();
            let group_ms = start.elapsed().as_secs_f64() * 1000.;
            let phase = Instant::now();
            let q = gpu
                .group_quotients(&group_keys, &witness, &committed, &challenges)
                .unwrap();
            let q_ms = phase.elapsed().as_secs_f64() * 1000.;
            let phase = Instant::now();
            let recursive = gpu
                .assemble_recursive(
                    lp,
                    &plan,
                    &fold_keys,
                    &[GroupMaterial {
                        witness: &witness,
                        commitment: &committed,
                        quotients: Some(&q),
                    }],
                )
                .unwrap();
            let assembly_ms = phase.elapsed().as_secs_f64() * 1000.;
            let phase = Instant::now();
            let next = gpu.commit_witness(&next_keys, &recursive.source).unwrap();
            let next_ms = phase.elapsed().as_secs_f64() * 1000.;
            let total = start.elapsed().as_secs_f64() * 1000.;
            std::hint::black_box(next);
            if repetition > 0 {
                let m = gpu.metrics();
                samples.push((total, format!("{n},{total:.6},{group_ms:.6},{q_ms:.6},{assembly_ms:.6},{next_ms:.6},{:.6},{:.6},{},{},{setup_ms:.6}\n",
                    m.gpu_seconds * 1000., m.submit_wait_seconds * 1000., m.host_inspected_bytes, recursive.domain.allocated_bytes())));
            }
        }
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        print!("{}", samples[1].1);
        csv.push_str(&samples[1].1);
    }
    fs::write(format!("{directory}/recursive-witness.csv"), csv).unwrap();
}
