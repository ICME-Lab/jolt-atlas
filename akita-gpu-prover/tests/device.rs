#![cfg(target_os = "macos")]
use akita_gpu_prover::{Gpu, ProofProgram, Term, F};
use akita_params::{
    ChallengeFieldOrder, GrindingPlan, GrindingRun, GrindingSite, SumcheckProtocol,
};
use akita_types::{
    GrindingSumcheckProver, GrindingSumcheckVerifier, ProverGrinding, VerifierGrinding,
};
use jolt_field::{One, Ring, Zero};
fn site(stage: u32, round: u32) -> GrindingSite {
    GrindingSite::SumcheckRound {
        protocol: SumcheckProtocol::Stage2,
        level: 0,
        stage,
        round,
    }
}
fn plan(rounds: &[usize], bits: u8) -> GrindingPlan {
    let order =
        ChallengeFieldOrder::from_field(128, 1, (-F::one()).to_canonical_u128() + 1).unwrap();
    GrindingPlan::new(
        rounds
            .iter()
            .enumerate()
            .flat_map(|(stage, &n)| {
                (0..n).map(move |r| {
                    GrindingRun::proof_of_work(site(stage as u32, r as u32), 1u64 << bits, order)
                        .unwrap()
                })
            })
            .collect(),
        order,
    )
    .unwrap()
}
struct Polynomial {
    values: Vec<F>,
    claim: F,
    degree: usize,
}
impl akita_sumcheck::SumcheckKernel<F> for Polynomial {
    fn finish(&mut self) -> Result<(), akita_error::AkitaError> {
        Ok(())
    }
    fn num_rounds(&self) -> usize {
        self.values.len().ilog2() as usize
    }
    fn degree_bound(&self) -> usize {
        self.degree
    }
    fn input_claim(&self) -> F {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        _: usize,
        _: F,
    ) -> Result<jolt_poly::UnivariatePoly<F>, akita_error::AkitaError> {
        let mut q = vec![F::zero(); self.degree + 1];
        for pair in self.values.as_chunks::<2>().0.iter() {
            let d = pair[1] - pair[0];
            if self.degree == 2 {
                q[0] += pair[0] * pair[0];
                q[1] += F::from_u64(2) * pair[0] * d;
                q[2] += d * d;
            } else {
                q[0] += pair[0];
                q[1] += d;
            }
        }
        Ok(jolt_poly::UnivariatePoly::new(q))
    }
    fn bind_challenge(&mut self, _: usize, r: F) -> Result<(), akita_error::AkitaError> {
        self.values = self
            .values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0] + r * (p[1] - p[0]))
            .collect();
        Ok(())
    }
}
#[test]
fn device_rounds_and_pow_match_native_bytes_without_cpu_round_trips() {
    let gpu = Gpu::new().unwrap();
    for (log, bits) in [(3, 0), (9, 4), (12, 4), (15, 8)] {
        let n = 1usize << log;
        let digits: Vec<_> = (0..n).map(|i| (i % 17) as i8 - 8).collect();
        let fields: Vec<_> = digits.iter().map(|&x| F::from_i64(x.into())).collect();
        let claim = fields.iter().map(|&x| x * x).sum();
        let schedule = plan(&[log], bits);
        let mut program = ProofProgram::new(&gpu, b"device-native-standard", &schedule).unwrap();
        let output = program
            .sumcheck(
                vec![gpu.digits(&digits).unwrap()],
                vec![Term::new(F::one(), &[0, 0]).unwrap()],
                &gpu.fields(&[claim]).unwrap(),
                site(0, 0),
            )
            .unwrap();
        gpu.reset_metrics();
        let started = std::time::Instant::now();
        let proof = program.run().unwrap();
        let wall = started.elapsed();
        let metrics = gpu.metrics();
        eprintln!("device log={log} grind_bits={} wall_ms={:.3} gpu_ms={:.3} dispatches={} submissions={}", schedule.runs()[0].grind_bits(), wall.as_secs_f64()*1000., metrics.gpu_seconds*1000., metrics.dispatches, metrics.submissions);
        assert_eq!(metrics.submissions, 1);
        let mut state = akita_transcript::new_prover_channel(b"device-native-standard");
        let mut grinding = ProverGrinding::new(&mut state, &schedule);
        let mut channel =
            GrindingSumcheckProver::<F, F>::new(&mut grinding, SumcheckProtocol::Stage2, 0, 0);
        let mut reference = Polynomial {
            values: fields,
            claim,
            degree: 2,
        };
        let (point, value) = akita_sumcheck::prove_sumcheck::<F, F, _, _>(
            &mut reference,
            &mut channel,
            akita_sumcheck::SumcheckShape::new(log, 2).unwrap(),
            0,
        )
        .unwrap();
        grinding.finish().unwrap();
        assert_eq!(proof, state.narg_string(), "log={log} bits={bits}");
        assert_eq!(gpu.public_values(&output.point).unwrap(), point);
        assert_eq!(gpu.public_values(&output.claim).unwrap(), [value]);
        assert_eq!(gpu.public_values(&output.values).unwrap(), reference.values);
        let mut state = akita_transcript::new_verifier_channel(b"device-native-standard", &proof);
        let mut grinding = VerifierGrinding::new(&mut state, &schedule);
        let mut channel =
            GrindingSumcheckVerifier::<F, F>::new(&mut grinding, SumcheckProtocol::Stage2, 0, 0);
        let replay = akita_sumcheck::verify_sumcheck_rounds::<F, F, _>(
            &mut channel,
            0,
            claim,
            akita_sumcheck::SumcheckShape::new(log, 2).unwrap(),
        )
        .unwrap();
        assert_eq!(replay.output_claim, value);
        grinding.finish().unwrap().check_eof(state).unwrap();
    }
}

struct Normalized {
    values: Vec<F>,
    tau: Vec<F>,
    round: usize,
    claim: F,
}
impl akita_sumcheck::EqFactoredSumcheckKernel<F> for Normalized {
    fn num_rounds(&self) -> usize {
        self.tau.len()
    }
    fn degree_bound(&self) -> usize {
        2
    }
    fn input_claim(&self) -> F {
        self.claim
    }
    fn current_tau(&self) -> F {
        self.tau[self.round]
    }
    fn round_polynomial(
        &mut self,
        _: usize,
        _: F,
    ) -> Result<jolt_poly::OmittedConstantPoly<F>, akita_error::AkitaError> {
        let mut q = vec![F::zero(); 3];
        for (i, p) in self.values.as_chunks::<2>().0.iter().enumerate() {
            let weight: F = self.tau[self.round + 1..]
                .iter()
                .enumerate()
                .map(|(j, &r)| if i & (1 << j) == 0 { F::one() - r } else { r })
                .product();
            let d = p[1] - p[0];
            q[0] += weight * p[0] * p[0];
            q[1] += weight * F::from_u64(2) * p[0] * d;
            q[2] += weight * d * d;
        }
        Ok(jolt_poly::OmittedConstantPoly::from_q_coefficients(q))
    }
    fn bind_challenge(&mut self, _: usize, r: F) -> Result<(), akita_error::AkitaError> {
        self.values = self
            .values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0] + r * (p[1] - p[0]))
            .collect();
        self.round += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), akita_error::AkitaError> {
        Ok(())
    }
}
#[test]
fn device_normalized_rounds_preserve_zero_equality_and_native_bytes() {
    let gpu = Gpu::new().unwrap();
    let log = 12;
    let n = 1 << log;
    let fields: Vec<_> = (0..n).map(|i| F::from_i64((i % 19) as i64 - 9)).collect();
    for first in [F::zero(), F::one()] {
        let mut tau: Vec<_> = (0..log)
            .map(|i| F::from_u128((i as u128 + 1) * 0x9129488235abcde123u128))
            .collect();
        tau[0] = first;
        let claim = fields
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                v * v
                    * tau
                        .iter()
                        .enumerate()
                        .map(|(j, &r)| if i & (1 << j) == 0 { F::one() - r } else { r })
                        .product::<F>()
            })
            .sum();
        let schedule = plan(&[log], 3);
        let mut program = ProofProgram::new(&gpu, b"device-native-equality", &schedule).unwrap();
        let kernel = akita_gpu_prover::Sumcheck::new(
            &gpu,
            vec![gpu.fields(&fields).unwrap()],
            vec![Term::new(F::one(), &[0, 0]).unwrap()],
        )
        .unwrap();
        let output = akita_gpu_prover::EqSumcheck::new(kernel, &tau)
            .unwrap()
            .record(&mut program, &gpu.fields(&[claim]).unwrap(), site(0, 0))
            .unwrap();
        gpu.reset_metrics();
        let proof = program.run().unwrap();
        assert_eq!(gpu.metrics().submissions, 1);
        let mut state = akita_transcript::new_prover_channel(b"device-native-equality");
        let mut grinding = ProverGrinding::new(&mut state, &schedule);
        let mut channel =
            GrindingSumcheckProver::<F, F>::new(&mut grinding, SumcheckProtocol::Stage2, 0, 0);
        let mut reference = Normalized {
            values: fields.clone(),
            tau: tau.clone(),
            round: 0,
            claim,
        };
        let (point, value) = akita_sumcheck::prove_eq_factored_sumcheck::<F, F, _, _>(
            &mut reference,
            &mut channel,
            akita_sumcheck::SumcheckShape::new(log, 2).unwrap(),
            0,
        )
        .unwrap();
        grinding.finish().unwrap();
        assert_eq!(proof, state.narg_string());
        assert_eq!(gpu.public_values(&output.point).unwrap(), point);
        assert_eq!(gpu.public_values(&output.claim).unwrap(), [value]);
    }
}
#[test]
fn dependent_sumchecks_and_messages_stay_in_one_gpu_submission() {
    let gpu = Gpu::new().unwrap();
    let fields: Vec<_> = (0..256).map(|i| F::from_i64(i - 128)).collect();
    let claim = fields.iter().map(|&v| v * v).sum();
    let schedule = plan(&[8, 2], 3);
    let mut program = ProofProgram::new(&gpu, b"device-dependent", &schedule).unwrap();
    let first = program
        .sumcheck(
            vec![gpu.fields(&fields).unwrap()],
            vec![Term::new(F::one(), &[0, 0]).unwrap()],
            &gpu.fields(&[claim]).unwrap(),
            site(0, 0),
        )
        .unwrap();
    program.send_fields(&first.values).unwrap();
    let second_claim = program
        .linear(&first.claim, &first.claim, F::from_u64(4), F::zero())
        .unwrap();
    let second = program
        .sumcheck(
            vec![gpu.repeat_columns(&first.claim, 4).unwrap()],
            vec![Term::new(F::one(), &[0]).unwrap()],
            &second_claim,
            site(1, 0),
        )
        .unwrap();
    program.send_fields(&second.values).unwrap();
    gpu.reset_metrics();
    let proof = program.run().unwrap();
    assert_eq!(gpu.metrics().submissions, 1);
    let mut state = akita_transcript::new_prover_channel(b"device-dependent");
    let mut grinding = ProverGrinding::new(&mut state, &schedule);
    let mut channel =
        GrindingSumcheckProver::<F, F>::new(&mut grinding, SumcheckProtocol::Stage2, 0, 0);
    let mut reference = Polynomial {
        values: fields,
        claim,
        degree: 2,
    };
    let (_, next) = akita_sumcheck::prove_sumcheck::<F, F, _, _>(
        &mut reference,
        &mut channel,
        akita_sumcheck::SumcheckShape::new(8, 2).unwrap(),
        0,
    )
    .unwrap();
    akita_types::stage2_w_eval::<F, F, _>(&mut grinding, 0, reference.values[0]).unwrap();
    let mut channel =
        GrindingSumcheckProver::<F, F>::new(&mut grinding, SumcheckProtocol::Stage2, 0, 1);
    let mut reference = Polynomial {
        values: vec![next; 4],
        claim: next * F::from_u64(4),
        degree: 1,
    };
    let (_, end) = akita_sumcheck::prove_sumcheck::<F, F, _, _>(
        &mut reference,
        &mut channel,
        akita_sumcheck::SumcheckShape::new(2, 1).unwrap(),
        0,
    )
    .unwrap();
    akita_types::stage2_w_eval::<F, F, _>(&mut grinding, 0, reference.values[0]).unwrap();
    grinding.finish().unwrap();
    assert_eq!(proof, state.narg_string());
    assert_eq!(gpu.public_values(&second.claim).unwrap(), [end]);
}
#[test]
fn invalid_claim_or_incomplete_schedule_has_no_cpu_fallback() {
    let gpu = Gpu::new().unwrap();
    let schedule = plan(&[3], 1);
    let mut program = ProofProgram::new(&gpu, b"device-invalid", &schedule).unwrap();
    assert!(program
        .sumcheck(
            vec![gpu.fields(&[F::one(); 8]).unwrap()],
            vec![Term::new(F::one(), &[0]).unwrap()],
            &gpu.fields(&[F::one()]).unwrap(),
            site(0, 0)
        )
        .is_ok());
    assert!(program.run().is_err());
    let program = ProofProgram::new(&gpu, b"device-incomplete", &schedule).unwrap();
    assert!(program.run().is_err());
}

#[test]
fn device_generated_point_drives_tensor_contraction_and_next_proof() {
    use akita_types::GrindingReplay;
    let gpu = Gpu::new().unwrap();
    let draw = GrindingSite::Stage1InterstageBatch { level: 0, stage: 7 };
    let order =
        ChallengeFieldOrder::from_field(128, 1, (-F::one()).to_canonical_u128() + 1).unwrap();
    let mut runs = vec![GrindingRun::proof_of_work(draw, 8, order).unwrap()];
    runs.extend_from_slice(plan(&[2], 3).runs());
    let schedule = GrindingPlan::new(runs, order).unwrap();
    let fields: Vec<_> = (0..256).map(|i| F::from_i64(i * 7 - 91)).collect();
    let public = [F::from_u64(17), F::from_u64(29)];
    let mut program = ProofProgram::new(&gpu, b"device-contraction", &schedule).unwrap();
    program
        .bind_instance(b"GPU tensor contraction statement")
        .unwrap();
    program
        .public_fields(&gpu.fields(&public).unwrap())
        .unwrap();
    let point = program.challenge(draw, 8).unwrap();
    let evaluation = program
        .contract(&gpu.fields(&fields).unwrap(), 1, &point)
        .unwrap();
    let claim = program
        .linear(&evaluation, &evaluation, F::from_u64(4), F::zero())
        .unwrap();
    let output = program
        .sumcheck(
            vec![gpu.repeat_columns(&evaluation, 4).unwrap()],
            vec![Term::new(F::one(), &[0]).unwrap()],
            &claim,
            site(0, 0),
        )
        .unwrap();
    program.send_fields(&evaluation).unwrap();
    gpu.reset_metrics();
    let proof = program.run().unwrap();
    assert_eq!(gpu.metrics().submissions, 1);
    let mut state = akita_transcript::new_prover_channel(b"device-contraction");
    akita_transcript::bind_instance(&mut state, b"GPU tensor contraction statement").unwrap();
    akita_transcript::public_extensions::<F, F, _>(
        &mut state,
        akita_transcript::ProtocolSiteId::default(),
        &public,
    )
    .unwrap();
    let mut grinding = ProverGrinding::new(&mut state, &schedule);
    let expected_point = grinding.grinded_ext_challenges::<F>(draw, 8).unwrap();
    let expected: F = fields
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            v * expected_point
                .iter()
                .enumerate()
                .map(|(bit, &r)| if i & (1 << bit) == 0 { F::one() - r } else { r })
                .product::<F>()
        })
        .sum();
    let mut channel =
        GrindingSumcheckProver::<F, F>::new(&mut grinding, SumcheckProtocol::Stage2, 0, 0);
    let mut reference = Polynomial {
        values: vec![expected; 4],
        claim: expected * F::from_u64(4),
        degree: 1,
    };
    akita_sumcheck::prove_sumcheck::<F, F, _, _>(
        &mut reference,
        &mut channel,
        akita_sumcheck::SumcheckShape::new(2, 1).unwrap(),
        0,
    )
    .unwrap();
    akita_types::stage2_w_eval::<F, F, _>(&mut grinding, 0, expected).unwrap();
    grinding.finish().unwrap();
    assert_eq!(proof, state.narg_string());
    assert_eq!(gpu.public_values(&point).unwrap(), expected_point);
    assert_eq!(gpu.public_values(&output.claim).unwrap(), [expected]);
}

#[test]
fn shared_prefix_scratch_and_streamed_sponge_preserve_proof() {
    use akita_gpu_prover::Sumcheck;
    let gpu = Gpu::new().unwrap();
    let log = 12;
    let n = 1 << log;
    let fields: Vec<_> = (0..n).map(|i| F::from_u64((i % 19) as u64)).collect();
    let claim: F = fields.iter().map(|&v| v * v).sum();
    let column = gpu.fields(&fields).unwrap();
    let input = gpu.fields(&[claim]).unwrap();
    let schedule = plan(&[log, log], 3);
    let build = |program: &mut ProofProgram<'_>, stage| {
        Sumcheck::new(
            &gpu,
            vec![column.clone()],
            vec![Term::new(F::one(), &[0, 0]).unwrap()],
        )
        .unwrap()
        .record(program, &input, site(stage, 0))
        .unwrap()
    };
    let mut together = ProofProgram::new(&gpu, b"streamed-prefix", &schedule).unwrap();
    let first = build(&mut together, 0);
    let scratch = together.workspace_bytes();
    together.send_fields(&first.claim).unwrap();
    let second = build(&mut together, 1);
    together.send_fields(&second.claim).unwrap();
    assert_eq!(together.workspace_bytes(), scratch);
    gpu.reset_metrics();
    let expected = together.run().unwrap();
    assert_eq!(gpu.metrics().submissions, 1);
    let mut streamed = ProofProgram::new(&gpu, b"streamed-prefix", &schedule).unwrap();
    let a = build(&mut streamed, 0);
    streamed.send_fields(&a.claim).unwrap();
    gpu.reset_metrics();
    let mut actual = streamed.flush().unwrap();
    assert_eq!(streamed.workspace_bytes(), 0);
    let b = build(&mut streamed, 1);
    streamed.send_fields(&b.claim).unwrap();
    actual.extend_from_slice(&streamed.run().unwrap());
    assert_eq!(gpu.metrics().submissions, 2);
    assert_eq!(actual, expected);
    assert_eq!(
        gpu.public_values(&a.claim).unwrap(),
        gpu.public_values(&first.claim).unwrap()
    );
    assert_eq!(
        gpu.public_values(&b.claim).unwrap(),
        gpu.public_values(&second.claim).unwrap()
    );
}

use crate::reference;

#[test]
#[ignore = "component timing on the actual Metal device"]
fn measure_device_program() {
    use akita_gpu_prover::Sumcheck;
    use reference::StandardReference;
    use std::time::Instant;
    let gpu = Gpu::new().unwrap();
    let mut csv = String::from("log,trial,path,prepare_ms,execute_ms,total_ms,gpu_ms,submissions,scratch_bytes,proof_bytes\n");
    for log in [14usize, 18, 20] {
        let n = 1 << log;
        let digits: Vec<_> = (0..n).map(|i| (i % 17) as i8 - 8).collect();
        let claim: F = digits
            .iter()
            .map(|&v| {
                let x = F::from_i64(v as i64);
                x * x
            })
            .sum();
        let column = gpu.digits(&digits).unwrap();
        let input = gpu.fields(&[claim]).unwrap();
        let terms = vec![Term::new(F::one(), &[0, 0]).unwrap()];
        let schedule = plan(&[log], 8);
        for trial in 0..4 {
            let mut proofs = Vec::new();
            for offset in 0..2 {
                let device = (trial + offset) % 2 == 0;
                gpu.reset_metrics();
                let start = Instant::now();
                let (prepare, execute, scratch, proof) = if device {
                    let mut program = ProofProgram::new(&gpu, b"device-timing", &schedule).unwrap();
                    Sumcheck::new(&gpu, vec![column.clone()], terms.clone())
                        .unwrap()
                        .record(&mut program, &input, site(0, 0))
                        .unwrap();
                    let scratch = program.workspace_bytes();
                    let prepare = start.elapsed().as_secs_f64() * 1000.;
                    let run = Instant::now();
                    let proof = program.run().unwrap();
                    (prepare, run.elapsed().as_secs_f64() * 1000., scratch, proof)
                } else {
                    let mut state = akita_transcript::new_prover_channel(b"device-timing");
                    let mut grinding = ProverGrinding::new(&mut state, &schedule);
                    let mut kernel =
                        Sumcheck::new(&gpu, vec![column.clone()], terms.clone()).unwrap();
                    let prepare = start.elapsed().as_secs_f64() * 1000.;
                    let run = Instant::now();
                    kernel
                        .prove_native(claim, &mut grinding, SumcheckProtocol::Stage2, 0, 0)
                        .unwrap();
                    grinding.finish().unwrap();
                    (
                        prepare,
                        run.elapsed().as_secs_f64() * 1000.,
                        0,
                        state.narg_string().to_vec(),
                    )
                };
                let metrics = gpu.metrics();
                if trial != 0 {
                    csv.push_str(&format!(
                        "{log},{trial},{},{prepare:.6},{execute:.6},{:.6},{:.6},{},{},{}\n",
                        if device { "device" } else { "host" },
                        prepare + execute,
                        metrics.gpu_seconds * 1000.,
                        metrics.submissions,
                        if device {
                            scratch.to_string()
                        } else {
                            String::new()
                        },
                        proof.len()
                    ));
                }
                proofs.push(proof);
            }
            assert_eq!(proofs[0], proofs[1]);
        }
    }
    std::fs::create_dir_all("measurements").unwrap();
    std::fs::write("measurements/device-program.csv", &csv).unwrap();
    eprintln!("{csv}");
}

#[test]
#[ignore = "targeted Metal bottleneck attribution; not a model benchmark"]
fn measure_device_bottlenecks() {
    use akita_gpu_prover::Sumcheck;
    use std::time::Instant;
    let gpu = Gpu::new().unwrap();
    let mut samples = String::from("log,trial,tail_limit,profiled,prepare_ms,execute_ms,gpu_ms,submissions,dispatches,proof_bytes,nonce_candidates\n");
    let mut stages = String::from("log,trial,tail_limit,kernel,dispatch,gpu_ms\n");
    for log in [14usize, 20] {
        let n = 1 << log;
        let digits: Vec<_> = (0..n).map(|i| (i % 17) as i8 - 8).collect();
        let claim: F = digits
            .iter()
            .map(|&v| {
                let x = F::from_i64(v as i64);
                x * x
            })
            .sum();
        let column = gpu.digits(&digits).unwrap();
        let input = gpu.fields(&[claim]).unwrap();
        let schedule = plan(&[log], 8);
        let mut expected = None;
        for trial in 0..5 {
            let limits = if trial % 2 == 0 {
                [512, 128, 32, 1]
            } else {
                [1, 32, 128, 512]
            };
            for limit in limits {
                let profiled = trial == 4;
                reference::TAIL_LIMIT.set(limit);
                let start = Instant::now();
                let mut program = ProofProgram::new(&gpu, b"device-timing", &schedule).unwrap();
                Sumcheck::new(
                    &gpu,
                    vec![column.clone()],
                    vec![Term::new(F::one(), &[0, 0]).unwrap()],
                )
                .unwrap()
                .record(&mut program, &input, site(0, 0))
                .unwrap();
                let prepare = start.elapsed().as_secs_f64() * 1000.;
                if profiled {
                    reference::dispatch_profile(true);
                }
                gpu.reset_metrics();
                let run = Instant::now();
                let proof = program.run().unwrap();
                let execute = run.elapsed().as_secs_f64() * 1000.;
                let profile = reference::dispatch_profile(false);
                let m = gpu.metrics();
                assert!(proof.len() >= log * 32);
                if let Some(old) = &expected {
                    assert_eq!(&proof, old);
                } else {
                    expected = Some(proof.clone());
                }
                // Native compressed quadratic messages contain two fields,
                // followed by a canonical nonce. Count the exact least-nonce
                // serial search work, not only the nominal difficulty.
                let mut cursor = 0;
                let mut candidates = 0u64;
                for _ in 0..log {
                    cursor += 32;
                    let mut nonce = 0u64;
                    let mut shift = 0;
                    loop {
                        let byte = proof[cursor];
                        cursor += 1;
                        nonce |= u64::from(byte & 127) << shift;
                        shift += 7;
                        if byte & 128 == 0 {
                            break;
                        }
                    }
                    candidates += nonce + 1;
                }
                assert_eq!(cursor, proof.len());
                if trial != 0 {
                    if !profiled {
                        samples.push_str(&format!("{log},{trial},{limit},{profiled},{prepare:.6},{execute:.6},{:.6},{},{},{},{candidates}\n",m.gpu_seconds*1000.,m.submissions,m.dispatches,proof.len()));
                    }
                    for (dispatch, (kernel, seconds)) in profile.iter().enumerate() {
                        stages.push_str(&format!(
                            "{log},{trial},{limit},{kernel},{dispatch},{:.6}\n",
                            seconds * 1000.
                        ));
                    }
                }
            }
        }
    }
    reference::TAIL_LIMIT.set(512);
    std::fs::create_dir_all("measurements").unwrap();
    std::fs::write("measurements/device-bottlenecks.csv", &samples).unwrap();
    std::fs::write("measurements/device-dispatches.csv", &stages).unwrap();
    eprintln!("{samples}");
}

#[test]
#[ignore = "compare degree-priced native Sumcheck with the historical PoW stress case"]
fn measure_degree_priced_sumcheck() {
    use akita_gpu_prover::{AkitaConfig, AkitaPlan, Sumcheck};
    use reference::StandardReference;
    use std::time::Instant;
    let gpu = Gpu::new().unwrap();
    let order =
        ChallengeFieldOrder::from_field(128, 1, (-F::one()).to_canonical_u128() + 1).unwrap();
    let mut csv=String::from("log,degree,loss,grind_bits,trial,path,prepare_ms,execute_ms,gpu_ms,submissions,proof_bytes\n");
    for log in [14usize, 20] {
        let n = 1 << log;
        let digits: Vec<_> = (0..n).map(|i| (i % 17) as i8 - 8).collect();
        let column = gpu.digits(&digits).unwrap();
        for (degree, loss) in [(2, 2), (2, 256), (3, 3), (4, 4), (5, 5)] {
            assert!(loss >= akita_params::polynomial_identity_loss_factor(degree).unwrap());
            let schedule = GrindingPlan::new(
                (0..log)
                    .map(|r| GrindingRun::proof_of_work(site(0, r as u32), loss, order).unwrap())
                    .collect(),
                order,
            )
            .unwrap();
            let claim: F = (0..17)
                .map(|i| {
                    let x = F::from_i64(i as i64 - 8);
                    let power = (0..degree).fold(F::one(), |a, _| a * x);
                    power * F::from_u64((n / 17 + usize::from(i < n % 17)) as u64)
                })
                .sum();
            let input = gpu.fields(&[claim]).unwrap();
            let terms = vec![Term::new(F::one(), &vec![0; degree]).unwrap()];
            for trial in 0..4 {
                let mut proofs = Vec::new();
                for offset in 0..2 {
                    let device = (trial + offset) % 2 == 0;
                    gpu.reset_metrics();
                    let start = Instant::now();
                    let (prepare, execute, proof) = if device {
                        let mut program =
                            ProofProgram::new(&gpu, b"degree-priced", &schedule).unwrap();
                        Sumcheck::new(&gpu, vec![column.clone()], terms.clone())
                            .unwrap()
                            .record(&mut program, &input, site(0, 0))
                            .unwrap();
                        let prepare = start.elapsed().as_secs_f64() * 1000.;
                        let run = Instant::now();
                        let proof = program.run().unwrap();
                        (prepare, run.elapsed().as_secs_f64() * 1000., proof)
                    } else {
                        let mut state = akita_transcript::new_prover_channel(b"degree-priced");
                        let mut grinding = ProverGrinding::new(&mut state, &schedule);
                        let mut kernel =
                            Sumcheck::new(&gpu, vec![column.clone()], terms.clone()).unwrap();
                        let prepare = start.elapsed().as_secs_f64() * 1000.;
                        let run = Instant::now();
                        kernel
                            .prove_native(claim, &mut grinding, SumcheckProtocol::Stage2, 0, 0)
                            .unwrap();
                        grinding.finish().unwrap();
                        (
                            prepare,
                            run.elapsed().as_secs_f64() * 1000.,
                            state.narg_string().to_vec(),
                        )
                    };
                    let m = gpu.metrics();
                    if trial != 0 {
                        csv.push_str(&format!("{log},{degree},{loss},{},{trial},{},{prepare:.6},{execute:.6},{:.6},{},{}\n",schedule.runs()[0].grind_bits(),if device {"device"}else{"host"},m.gpu_seconds*1000.,m.submissions,proof.len()));
                    }
                    proofs.push(proof);
                }
                assert_eq!(proofs[0], proofs[1]);
            }
        }
    }
    let mut plans = String::from("variables,kind,site,grind_bits,loss,multiplicity\n");
    for variables in [16, 20] {
        let plan = AkitaPlan::standard(variables, 1).unwrap();
        let root = &plan.schedule().root.params;
        let layout = root
            .opening_layout_for_final_group(root.final_group().profile.group)
            .unwrap();
        let grinding = akita_config::derive_transcript_grinding_plan::<AkitaConfig>(
            plan.schedule(),
            &layout,
            None,
        )
        .unwrap();
        for run in grinding.runs() {
            // Debug site contains commas; quote that CSV field.
            plans.push_str(&format!(
                "{variables},{:?},\"{:?}\",{},{},{}\n",
                run.kind(),
                run.site(),
                run.grind_bits(),
                run.loss_factor(),
                run.multiplicity()
            ));
        }
    }
    std::fs::write("measurements/degree-priced-sumcheck.csv", &csv).unwrap();
    std::fs::write("measurements/native-grinding-plans.csv", &plans).unwrap();
    eprintln!("{csv}");
}

#[test]
#[ignore = "isolate hash overhead at native difficulty and inspect compiled pipeline resources"]
fn measure_native_hash_cost() {
    use akita_gpu_prover::Sumcheck;
    let gpu = Gpu::new().unwrap();
    let log = 20;
    let n = 1 << log;
    let digits: Vec<_> = (0..n).map(|i| (i % 17) as i8 - 8).collect();
    let column = gpu.digits(&digits).unwrap();
    let claim: F = (0..17)
        .map(|i| {
            F::from_i64(i as i64 - 8)
                * F::from_i64(i as i64 - 8)
                * F::from_u64((n / 17 + usize::from(i < n % 17)) as u64)
        })
        .sum();
    let input = gpu.fields(&[claim]).unwrap();
    let mut csv = String::from("loss,grind_bits,trial,kernel,gpu_ms\n");
    for (loss, exponent) in [(2, 1), (256, 8)] {
        let schedule = plan(&[log], exponent);
        for trial in 0..4 {
            reference::TAIL_LIMIT.set(1);
            let mut program = ProofProgram::new(&gpu, b"degree-priced", &schedule).unwrap();
            Sumcheck::new(
                &gpu,
                vec![column.clone()],
                vec![Term::new(F::one(), &[0, 0]).unwrap()],
            )
            .unwrap()
            .record(&mut program, &input, site(0, 0))
            .unwrap();
            reference::dispatch_profile(true);
            program.run().unwrap();
            let profile = reference::dispatch_profile(false);
            if trial != 0 {
                for (kernel, seconds) in profile {
                    csv.push_str(&format!(
                        "{loss},{},{trial},{kernel},{:.6}\n",
                        schedule.runs()[0].grind_bits(),
                        seconds * 1000.
                    ));
                }
            }
        }
    }
    reference::TAIL_LIMIT.set(512);
    let mut resources = String::from("kernel,simd_width,max_threads,static_shared_bytes\n");
    for name in [
        "round_sum",
        "reduce",
        "device_round",
        "device_draw",
        "device_tail",
    ] {
        let p = gpu.library.pipeline(name).unwrap();
        resources.push_str(&format!(
            "{name},{},{},{}\n",
            p.thread_execution_width(),
            p.max_total_threads_per_threadgroup(),
            p.static_threadgroup_memory_length()
        ));
    }
    std::fs::write("measurements/native-hash-cost.csv", csv).unwrap();
    std::fs::write("measurements/pipeline-resources.csv", resources).unwrap();
}

#[test]
fn compressed_quadratics_preserve_mixed_terms_and_reject_false_claims() {
    use akita_gpu_prover::{EqSumcheck, Sumcheck};
    use reference::{EqReference, StandardReference};
    let gpu = Gpu::new().unwrap();
    let log = 12;
    let n = 1 << log;
    let fields: Vec<Vec<F>> = (0..3)
        .map(|c| {
            (0..n)
                .map(|i| {
                    F::from_u128(
                        (i as u128 + 1) * 0x513577abcdefu128 + (c as u128 + 1) * 0x7583315791u128,
                    )
                })
                .collect()
        })
        .collect();
    let columns: Vec<_> = fields.iter().map(|v| gpu.fields(v).unwrap()).collect();
    let terms = vec![
        Term::new(F::from_u64(7), &[]).unwrap(),
        Term::new(-F::one(), &[0]).unwrap(),
        Term::new(F::from_u64(3), &[0, 1]).unwrap(),
        Term::new(F::from_u64(11), &[2, 2]).unwrap(),
    ];
    let values: Vec<F> = (0..n)
        .map(|i| {
            terms
                .iter()
                .map(|t| {
                    t.evaluate(&fields.iter().map(|v| v[i]).collect::<Vec<_>>())
                        .unwrap()
                })
                .sum()
        })
        .collect();
    for mode in 0..3 {
        let mut tau: Vec<F> = (0..log).map(|i| F::from_u64((i + 3) as u64)).collect();
        tau[0] = if mode == 1 { F::zero() } else { F::one() };
        let claim: F = values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                v * if mode == 0 {
                    F::one()
                } else {
                    tau.iter()
                        .enumerate()
                        .map(|(j, &r)| if i & (1 << j) == 0 { F::one() - r } else { r })
                        .product()
                }
            })
            .sum();
        let protocol = if mode == 0 {
            SumcheckProtocol::Stage2
        } else {
            SumcheckProtocol::Stage1
        };
        let first_site = GrindingSite::SumcheckRound {
            protocol,
            level: 0,
            stage: 0,
            round: 0,
        };
        let order =
            ChallengeFieldOrder::from_field(128, 1, (-F::one()).to_canonical_u128() + 1).unwrap();
        let schedule = GrindingPlan::new(
            (0..log)
                .map(|round| {
                    GrindingRun::proof_of_work(
                        GrindingSite::SumcheckRound {
                            protocol,
                            level: 0,
                            stage: 0,
                            round: round as u32,
                        },
                        if mode == 0 { 2 } else { 3 },
                        order,
                    )
                    .unwrap()
                })
                .collect(),
            order,
        )
        .unwrap();
        let mut program = ProofProgram::new(&gpu, b"mixed-quadratic", &schedule).unwrap();
        let kernel = Sumcheck::new(&gpu, columns.clone(), terms.clone()).unwrap();
        let output = if mode == 0 {
            kernel
                .record(&mut program, &gpu.fields(&[claim]).unwrap(), first_site)
                .unwrap()
        } else {
            EqSumcheck::new(kernel, &tau)
                .unwrap()
                .record(&mut program, &gpu.fields(&[claim]).unwrap(), first_site)
                .unwrap()
        };
        let proof = program.run().unwrap();
        let mut channel = akita_transcript::new_prover_channel(b"mixed-quadratic");
        let mut grinding = ProverGrinding::new(&mut channel, &schedule);
        let mut kernel = Sumcheck::new(&gpu, columns.clone(), terms.clone()).unwrap();
        let (point, end) = if mode == 0 {
            kernel
                .prove_native(claim, &mut grinding, SumcheckProtocol::Stage2, 0, 0)
                .unwrap()
        } else {
            EqSumcheck::new(kernel, &tau)
                .unwrap()
                .prove_native(claim, &mut grinding, 0, 0)
                .unwrap()
        };
        grinding.finish().unwrap();
        assert_eq!(proof, channel.narg_string());
        assert_eq!(gpu.public_values(&output.point).unwrap(), point);
        assert_eq!(gpu.public_values(&output.claim).unwrap(), [end]);
        let mut invalid = ProofProgram::new(&gpu, b"mixed-quadratic", &schedule).unwrap();
        let kernel = Sumcheck::new(&gpu, columns.clone(), terms.clone()).unwrap();
        if mode == 0 {
            kernel
                .record(
                    &mut invalid,
                    &gpu.fields(&[claim + F::one()]).unwrap(),
                    first_site,
                )
                .unwrap();
        } else {
            EqSumcheck::new(kernel, &tau)
                .unwrap()
                .record(
                    &mut invalid,
                    &gpu.fields(&[claim + F::one()]).unwrap(),
                    first_site,
                )
                .unwrap();
        }
        assert!(invalid.run().is_err());
    }
}

#[test]
#[ignore = "compare fused shader components without production switches"]
fn measure_fused_variants() {
    use std::time::Instant;
    let current = include_str!("../src/prover.metal");
    let a = current.find("struct DeviceState {").unwrap();
    let b = current.find("inline void device_absorb_field").unwrap();
    let interleaved = format!(
        "{}{}{}",
        &current[..a],
        include_str!("support/keccak32.metal"),
        &current[b..]
    );
    let generic = current.replace("if(compressed && degree==2) {", "if(false) {");
    let batches = current.replace("uint width=p.bits<=5 ? 32 : TG;", "uint width=TG;");
    let sources = [
        ("fused", current.to_owned()),
        ("keccak32", interleaved),
        ("generic_quadratic", generic),
        ("fixed_batch128", batches),
    ];
    let gpus: Vec<_> = sources
        .iter()
        .map(|(_, source)| Gpu::compile(source).unwrap())
        .collect();
    let log = 20;
    let n = 1 << log;
    let digits: Vec<_> = (0..n).map(|i| (i % 17) as i8 - 8).collect();
    let columns: Vec<_> = gpus.iter().map(|g| g.digits(&digits).unwrap()).collect();
    let mut csv = String::from(
        "variant,degree,loss,grind_bits,trial,total_ms,gpu_ms,dispatches,submissions\n",
    );
    for (degree, loss, exponent) in [(2, 2, 1), (2, 256, 8), (3, 4, 2)] {
        let claim: F = (0..17)
            .map(|i| {
                (0..degree).fold(F::one(), |v, _| v * F::from_i64(i as i64 - 8))
                    * F::from_u64((n / 17 + usize::from(i < n % 17)) as u64)
            })
            .sum();
        let inputs: Vec<_> = gpus.iter().map(|g| g.fields(&[claim]).unwrap()).collect();
        let schedule = plan(&[log], exponent);
        for trial in 0..5 {
            let mut proofs = Vec::new();
            let indices: Vec<_> = if trial % 2 == 0 {
                (0..4).collect()
            } else {
                (0..4).rev().collect()
            };
            for i in indices {
                let gpu = &gpus[i];
                gpu.reset_metrics();
                let started = Instant::now();
                let mut program = ProofProgram::new(gpu, b"degree-priced", &schedule).unwrap();
                program
                    .sumcheck(
                        vec![columns[i].clone()],
                        vec![Term::new(F::one(), &vec![0; degree]).unwrap()],
                        &inputs[i],
                        site(0, 0),
                    )
                    .unwrap();
                let proof = program.run().unwrap();
                let total = started.elapsed().as_secs_f64() * 1000.;
                let m = gpu.metrics();
                assert_eq!(m.submissions, 1);
                if trial != 0 {
                    csv.push_str(&format!(
                        "{},{degree},{loss},{},{trial},{total:.6},{:.6},{},{}\n",
                        sources[i].0,
                        schedule.runs()[0].grind_bits(),
                        m.gpu_seconds * 1000.,
                        m.dispatches,
                        m.submissions
                    ));
                }
                proofs.push(proof);
            }
            for p in &proofs[1..] {
                assert_eq!(p, &proofs[0]);
            }
        }
    }
    std::fs::write("measurements/fused-variants.csv", csv).unwrap();
}
