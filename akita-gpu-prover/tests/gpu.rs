#![cfg(target_os = "macos")]
#[path = "support/reference.rs"]
mod reference;
use reference::GpuReference;

use akita_gpu_prover::{Column, DigitPart, Error, Gpu, Sumcheck, Term, F};
use jolt_field::{One, Ring, Zero};
use jolt_sumcheck::{prove_single, verify_single, ProveRounds, SingleFormat, SingleInstance};
use jolt_transcript::{protocol_tag, prover_transcript, verifier_transcript, Keccak};

fn value(seed: usize) -> F {
    F::from_u128((seed as u128).wrapping_mul(0x349129835791321fedcba987654321u128))
}
fn eq_at(point: &[F], i: usize) -> F {
    point
        .iter()
        .enumerate()
        .map(|(bit, &r)| if i & (1 << bit) == 0 { F::one() - r } else { r })
        .product()
}
fn evaluate(values: &[F], point: &[F]) -> F {
    values
        .iter()
        .enumerate()
        .map(|(i, &v)| v * eq_at(point, i))
        .sum()
}

fn check(
    gpu: &Gpu,
    columns: Vec<Column>,
    reference: &[Vec<F>],
    terms: &[Term],
    gram: bool,
) -> Vec<Vec<F>> {
    let sum = (0..reference[0].len())
        .map(|i| {
            let v: Vec<_> = reference.iter().map(|c| c[i]).collect();
            terms.iter().map(|t| t.evaluate(&v).unwrap()).sum::<F>()
        })
        .sum();
    let mut kernel = Sumcheck::new(gpu, columns, terms.to_vec()).unwrap();
    if gram {
        kernel.prepare_gram(3).unwrap();
    }
    let instance = SingleInstance {
        input_claim: sum,
        rounds: kernel.num_rounds(),
        degree: kernel.degree(),
        format: SingleFormat::Compressed,
    };
    let tag = protocol_tag(b"akita-gpu-kernel-test/v1");
    let statement = [17u8; 32];
    let mut prover = prover_transcript::<Keccak>(&tag, &statement);
    let (proof, reduction) = prove_single(&mut kernel, &instance, &mut prover).unwrap();
    let terminals = kernel.terminal_values().unwrap();
    for (&got, c) in terminals.iter().zip(reference) {
        assert_eq!(got, evaluate(c, &reduction.challenges));
    }
    assert_eq!(
        kernel.terminal_expression().unwrap(),
        reduction.output_claim
    );
    let narg = prover.narg_string();
    let mut verifier = verifier_transcript::<Keccak>(&tag, &statement, narg);
    let checked = verify_single(&instance, &proof, &mut verifier).unwrap();
    assert_eq!(checked, reduction);
    let expected = terms
        .iter()
        .map(|t| t.evaluate(&terminals).unwrap())
        .sum::<F>();
    assert_eq!(checked.output_claim, expected);
    proof.rounds
}

#[test]
fn gpu_products_replay_in_the_cpu_sumcheck_verifier() {
    let gpu = Gpu::new().unwrap();
    let data: Vec<_> = (0..4)
        .map(|c| (0..512).map(|i| value(i + 17 * c)).collect::<Vec<_>>())
        .collect();
    let columns = data.iter().map(|c| gpu.fields(c).unwrap()).collect();
    let terms = [
        Term::new(value(2), &[0, 1, 2, 3]).unwrap(),
        Term::new(value(3), &[1, 1]).unwrap(),
        Term::new(value(5), &[]).unwrap(),
    ];
    check(&gpu, columns, &data, &terms, false);
}

#[test]
fn compact_sources_and_factored_equality_stay_exact() {
    let gpu = Gpu::new().unwrap();
    let addresses: Vec<_> = (0..32).map(|i| (i % 17) as u8).collect();
    let digits: Vec<_> = (0..512).map(|i| ((i * 17) % 256) as u8 as i8).collect();
    let point: Vec<_> = (0..9).map(value).collect();
    let hot = gpu.one_hot(&addresses).unwrap();
    assert_eq!(hot.allocated_bytes(), 32);
    let compact = gpu.digits(&digits).unwrap();
    assert_eq!(compact.allocated_bytes(), 512);
    let equality = gpu.equality(&point).unwrap();
    assert_eq!(equality.allocated_bytes(), 144);
    let reference = vec![
        (0..512)
            .map(|i| F::from_u64(u64::from(addresses[i / 16] as usize == i % 16)))
            .collect(),
        digits.iter().map(|&d| F::from_i64(i64::from(d))).collect(),
        (0..512).map(|i| eq_at(&point, i)).collect(),
    ];
    let terms = [
        Term::new(value(9), &[0, 1, 2]).unwrap(),
        Term::new(F::one(), &[0, 0, 2]).unwrap(),
    ];
    check(
        &gpu,
        vec![hot, compact, equality],
        &reference,
        &terms,
        false,
    );
}

#[test]
fn gram_rounds_produce_the_same_messages_as_direct_gpu_rounds() {
    let gpu = Gpu::new().unwrap();
    let data: Vec<_> = (0..3)
        .map(|c| (0..1024).map(|i| value(i + 31 * c)).collect::<Vec<_>>())
        .collect();
    let terms = [
        Term::new(value(2), &[0, 1]).unwrap(),
        Term::new(value(7), &[1, 2]).unwrap(),
    ];
    let direct = check(
        &gpu,
        data.iter().map(|c| gpu.fields(c).unwrap()).collect(),
        &data,
        &terms,
        false,
    );
    let gram = check(
        &gpu,
        data.iter().map(|c| gpu.fields(c).unwrap()).collect(),
        &data,
        &terms,
        true,
    );
    assert_eq!(direct, gram);
}

#[test]
fn balanced_digits_roundtrip_and_reject_a_lost_carry() {
    let gpu = Gpu::new().unwrap();
    let modulus = u128::MAX - 0xffffa7f6;
    let input = vec![
        F::zero(),
        F::one(),
        -F::one(),
        F::from_i64(i64::MIN),
        F::from_i64(i64::MAX),
        F::from_u128(modulus / 2),
        F::from_u128(modulus / 2 + 1),
        F::from_u128(modulus - 1),
        value(712),
    ];
    let fields = gpu.fields(&input).unwrap();
    for bits in [2, 4, 6, 8] {
        let depth = 128usize.div_ceil(bits as usize) + 1;
        let digits = gpu.decompose(&fields, bits, depth).unwrap();
        let output = gpu.recompose(&digits, bits, depth).unwrap();
        assert_eq!(gpu.public_values(&output).unwrap(), input);
    }
    assert!(matches!(
        gpu.decompose(&fields, 4, 1),
        Err(Error::Arithmetic(_))
    ));
}

#[test]
fn crt_ntt_commitments_match_independent_negacyclic_convolution() {
    let gpu = Gpu::new().unwrap();
    for degree in [2, 16, 512] {
        let (rows, cols) = (2, 3);
        let matrix: Vec<_> = (0..rows * cols * degree)
            .map(|i| {
                if i % 7 == 0 {
                    -value(i + 1)
                } else {
                    value(i + 1)
                }
            })
            .collect();
        let digits: Vec<_> = (0..cols * degree)
            .map(|i| ((i * 29 + 3) % 256) as u8 as i8)
            .collect();
        let key = gpu.ring_key(&matrix, rows, cols, degree).unwrap();
        let source = gpu.digits(&digits).unwrap();
        for _ in 0..2 {
            let actual = gpu.inner_commit(&key, &source).unwrap();
            let got = gpu.public_values(&actual).unwrap();
            let mut expected = vec![F::zero(); rows * degree];
            for r in 0..rows {
                for c in 0..cols {
                    for i in 0..degree {
                        for j in 0..degree {
                            let product = matrix[(r * cols + c) * degree + i]
                                * F::from_i64(i64::from(digits[c * degree + j]));
                            let target = r * degree + (i + j) % degree;
                            if i + j < degree {
                                expected[target] += product;
                            } else {
                                expected[target] -= product;
                            }
                        }
                    }
                }
            }
            assert_eq!(got, expected, "degree {degree}");
        }
    }
}

#[test]
fn source_validation_and_wrong_sum_are_rejected() {
    let gpu = Gpu::new().unwrap();
    assert!(gpu.one_hot(&[17]).is_err());
    assert!(gpu.fields(&[]).is_err());
    let digits = gpu.digits(&[-128, 127, -1, 0, 1, 2, 3, 4]).unwrap();
    let expected = [-128i64, 127, -1, 0, 1, 2, 3, 4]
        .iter()
        .map(|&x| F::from_i64(x * x))
        .sum::<F>();
    assert_eq!(gpu.digit_norm(&digits).unwrap(), expected);
    let mut kernel =
        Sumcheck::new(&gpu, vec![digits], vec![Term::new(F::one(), &[0]).unwrap()]).unwrap();
    assert!(kernel.prove_round(None, 0, F::zero()).is_err());
}

#[test]
fn linear_maps_feed_the_next_gpu_computation() {
    let gpu = Gpu::new().unwrap();
    let a: Vec<_> = (0..16).map(value).collect();
    let b: Vec<_> = (16..32).map(value).collect();
    let combined = gpu
        .linear(
            &gpu.fields(&a).unwrap(),
            &gpu.fields(&b).unwrap(),
            value(2),
            value(3),
        )
        .unwrap();
    let expected: Vec<_> = a
        .iter()
        .zip(&b)
        .map(|(&a, &b)| value(2) * a + value(3) * b)
        .collect();
    assert_eq!(gpu.public_values(&combined).unwrap(), expected);
    check(
        &gpu,
        vec![combined],
        &[expected],
        &[Term::new(F::one(), &[0, 0]).unwrap()],
        false,
    );
}

#[test]
fn virtual_range_image_needs_no_expanded_witness() {
    let gpu = Gpu::new().unwrap();
    let digits: Vec<i8> = (0..512).map(|i| (i % 8) as i8 - 4).collect();
    let source = gpu.digits(&digits).unwrap();
    let image = gpu.range_image(&source).unwrap();
    assert_eq!(image.allocated_bytes(), source.allocated_bytes());
    let point: Vec<_> = (0..9).map(|i| value(i + 103)).collect();
    let reference = vec![
        digits
            .iter()
            .map(|&d| {
                let d = i64::from(d);
                F::from_i64(d * (d + 1))
            })
            .collect(),
        (0..512).map(|i| eq_at(&point, i)).collect(),
    ];
    // R(S)=S(S-2)(S-6)(S-12). The equality factor prevents cancellation.
    let terms = [
        Term::new(F::one(), &[0, 0, 0, 0, 1]).unwrap(),
        Term::new(F::from_i64(-20), &[0, 0, 0, 1]).unwrap(),
        Term::new(F::from_i64(108), &[0, 0, 1]).unwrap(),
        Term::new(F::from_i64(-144), &[0, 1]).unwrap(),
    ];
    check(
        &gpu,
        vec![image, gpu.equality(&point).unwrap()],
        &reference,
        &terms,
        false,
    );
}

#[test]
fn response_norm_is_an_integer_and_never_wraps_modulo_the_field() {
    let gpu = Gpu::new().unwrap();
    let values = [F::from_i64(i64::MIN), F::from_i64(i64::MAX), F::one()];
    let expected = (1u128 << 126) + (i64::MAX as u128).pow(2) + 1;
    assert_eq!(
        gpu.response_norm(&gpu.fields(&values).unwrap()).unwrap(),
        expected
    );
    let large = F::from_u128(u128::from(u64::MAX));
    assert_eq!(
        gpu.response_norm(&gpu.fields(&[-large]).unwrap()).unwrap(),
        u128::from(u64::MAX).pow(2)
    );
    assert!(gpu
        .response_norm(&gpu.fields(&[large, large]).unwrap())
        .is_err());
    assert!(gpu
        .response_norm(&gpu.fields(&[F::from_u128(1u128 << 64)]).unwrap())
        .is_err());
    let many: Vec<_> = (0..513).map(|i| F::from_i64(i - 256)).collect();
    let exact = (0..513i128)
        .map(|i| ((i - 256) * (i - 256)) as u128)
        .sum::<u128>();
    assert_eq!(
        gpu.response_norm(&gpu.fields(&many).unwrap()).unwrap(),
        exact
    );
}

#[test]
fn one_hot_commit_and_gpu_generated_digits_feed_commitment_kernels() {
    let gpu = Gpu::new().unwrap();
    let addresses: Vec<_> = (0..64).map(|i| (i % 17) as u8).collect();
    let explicit: Vec<_> = (0..1024)
        .map(|i| i8::from(addresses[i / 16] as usize == i % 16))
        .collect();
    let matrix: Vec<_> = (0..2 * 2 * 512).map(value).collect();
    let key = gpu.ring_key(&matrix, 2, 2, 512).unwrap();
    let packed = gpu.one_hot(&addresses).unwrap();
    let digits = gpu.digits(&explicit).unwrap();
    assert_eq!(packed.allocated_bytes(), 64);
    let got = gpu.inner_commit(&key, &packed).unwrap();
    let reference = gpu.inner_commit(&key, &digits).unwrap();
    assert_eq!(
        gpu.public_values(&got).unwrap(),
        gpu.public_values(&reference).unwrap()
    );

    let response: Vec<_> = (0..32).map(|i| F::from_i64(i - 16)).collect();
    let response = gpu.fields(&response).unwrap();
    let generated = gpu.decompose(&response, 4, 4).unwrap();
    let next_matrix: Vec<_> = (0..128).map(|i| value(i + 712)).collect();
    let next_key = gpu.ring_key(&next_matrix, 1, 8, 16).unwrap();
    let committed = gpu.inner_commit(&next_key, &generated).unwrap();
    assert_eq!(committed.len(), 16);
    // The generated source remains a packed GPU allocation, not a readback.
    assert_eq!(generated.allocated_bytes(), 128);
}

#[test]
fn recursive_digit_regions_are_assembled_without_a_host_readback() {
    let gpu = Gpu::new().unwrap();
    let a = gpu.digits(&[-4, -3, -2, -1, 0, 1, 2, 3, 4]).unwrap();
    let b = gpu.digits(&[7, 6, 5, 4, 3, 2, 1, 0]).unwrap();
    for destination in [7, 9] {
        let parts = [
            DigitPart {
                source: &a,
                range: 2..9,
                destination: 0,
            },
            DigitPart {
                source: &b,
                range: 0..8,
                destination,
            },
        ];
        let assembled = gpu.assemble_digits(25, &parts).unwrap();
        let mut reference = [0i64; 25];
        reference[..7].copy_from_slice(&[-2, -1, 0, 1, 2, 3, 4]);
        reference[destination..destination + 8].copy_from_slice(&[7, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(
            gpu.public_values(&assembled).unwrap(),
            reference
                .iter()
                .map(|&v| F::from_i64(v))
                .collect::<Vec<_>>()
        );
    }
    let invalid = [
        DigitPart {
            source: &a,
            range: 0..5,
            destination: 0,
        },
        DigitPart {
            source: &b,
            range: 0..5,
            destination: 4,
        },
    ];
    assert!(gpu.assemble_digits(16, &invalid).is_err());
}

// These channels exercise the unmodified Akita proof-stream driver. They do
// not claim to supply the PCS schedule's grinding or authenticate end values.
struct NativeProver(akita_transcript::ProverChannel);
struct NativeVerifier<'a>(akita_transcript::VerifierChannel<'a>);
fn site(
    invocation: u32,
    round: u32,
    role: akita_sumcheck::SumcheckRole,
) -> akita_transcript::ProtocolSiteId {
    akita_transcript::ProtocolSiteId {
        family: akita_transcript::SITE_FAMILY_SUMCHECK,
        invocation,
        round,
        detail: role as u32,
        ..Default::default()
    }
}
impl akita_sumcheck::SumcheckProverChannel<F> for NativeProver {
    fn state_mut(&mut self) -> &mut akita_transcript::ProverChannel {
        &mut self.0
    }
    fn sumcheck_site(
        &self,
        i: u32,
        r: u32,
        s: akita_sumcheck::SumcheckRole,
    ) -> akita_transcript::ProtocolSiteId {
        site(i, r, s)
    }
    fn round_challenge(&mut self, i: u32, r: u32) -> Result<F, akita_error::AkitaError> {
        akita_transcript::ext_challenge::<F, _>(
            &mut self.0,
            site(i, r, akita_sumcheck::SumcheckRole::Challenge),
        )
    }
}
impl<'a> akita_sumcheck::SumcheckVerifierChannel<'a, F> for NativeVerifier<'a> {
    fn state_mut(&mut self) -> &mut akita_transcript::VerifierChannel<'a> {
        &mut self.0
    }
    fn sumcheck_site(
        &self,
        i: u32,
        r: u32,
        s: akita_sumcheck::SumcheckRole,
    ) -> akita_transcript::ProtocolSiteId {
        site(i, r, s)
    }
    fn round_challenge(&mut self, i: u32, r: u32) -> Result<F, akita_error::AkitaError> {
        akita_transcript::ext_challenge::<F, _>(
            &mut self.0,
            site(i, r, akita_sumcheck::SumcheckRole::Challenge),
        )
    }
}
#[test]
fn native_akita_driver_accepts_gpu_rounds_and_rejects_altered_proof() {
    use akita_gpu_prover::EqSumcheck;
    let gpu = Gpu::new().unwrap();
    let digits: Vec<_> = (0..512).map(|i| (i % 16) as i8 - 8).collect();
    let dense: Vec<_> = digits.iter().map(|&x| F::from_i64(i64::from(x))).collect();
    let make = || {
        Sumcheck::new(
            &gpu,
            vec![gpu.digits(&digits).unwrap()],
            vec![Term::new(F::one(), &[0, 0]).unwrap()],
        )
        .unwrap()
    };
    let claim = dense.iter().map(|&x| x * x).sum();
    let mut kernel = NativeSumcheck {
        kernel: make(),
        claim,
    };
    let shape = akita_sumcheck::SumcheckShape::new(9, 2).unwrap();
    let mut prover = NativeProver(akita_transcript::new_prover_channel(b"gpu-native-standard"));
    let (point, claim) =
        akita_sumcheck::prove_sumcheck::<F, F, _, _>(&mut kernel, &mut prover, shape, 3).unwrap();
    assert_eq!(claim, evaluate(&dense, &point) * evaluate(&dense, &point));
    let proof = prover.0.narg_string();
    let mut verifier = NativeVerifier(akita_transcript::new_verifier_channel(
        b"gpu-native-standard",
        proof,
    ));
    let result = akita_sumcheck::verify_sumcheck_rounds::<F, F, _>(
        &mut verifier,
        3,
        dense.iter().map(|&x| x * x).sum(),
        shape,
    )
    .unwrap();
    assert_eq!(result.challenges, point);
    assert_eq!(result.output_claim, claim);
    verifier.0.check_eof().unwrap();
    for tau in [
        (0..9).map(value).collect::<Vec<_>>(),
        vec![F::zero(); 9],
        vec![F::one(); 9],
    ] {
        let claim = (0..512).map(|i| dense[i] * dense[i] * eq_at(&tau, i)).sum();
        let mut kernel = NativeEq {
            kernel: EqSumcheck::new(make(), &tau).unwrap(),
            claim,
        };
        let mut prover = NativeProver(akita_transcript::new_prover_channel(b"gpu-native-eq"));
        let (point, output) = akita_sumcheck::prove_eq_factored_sumcheck::<F, F, _, _>(
            &mut kernel,
            &mut prover,
            shape,
            4,
        )
        .unwrap();
        assert_eq!(output, kernel.kernel.terminal_expression().unwrap());
        let expected = |point: &[F]| Ok(evaluate(&dense, point) * evaluate(&dense, point));
        let proof = prover.0.narg_string();
        let mut verifier = NativeVerifier(akita_transcript::new_verifier_channel(
            b"gpu-native-eq",
            proof,
        ));
        assert_eq!(
            akita_sumcheck::verify_eq_factored_sumcheck::<F, F, _, _>(
                &tau,
                claim,
                shape,
                &mut verifier,
                4,
                expected
            )
            .unwrap(),
            point
        );
        verifier.0.check_eof().unwrap();
        let mut altered = proof.to_vec();
        altered[0] ^= 1;
        let mut verifier = NativeVerifier(akita_transcript::new_verifier_channel(
            b"gpu-native-eq",
            &altered,
        ));
        assert!(akita_sumcheck::verify_eq_factored_sumcheck::<F, F, _, _>(
            &tau,
            claim,
            shape,
            &mut verifier,
            4,
            expected
        )
        .is_err());
        let mut wrong = NativeEq {
            kernel: EqSumcheck::new(make(), &tau).unwrap(),
            claim: claim + F::one(),
        };
        let mut prover = NativeProver(akita_transcript::new_prover_channel(b"gpu-native-eq"));
        assert!(akita_sumcheck::prove_eq_factored_sumcheck::<F, F, _, _>(
            &mut wrong,
            &mut prover,
            shape,
            4
        )
        .is_err());
    }
}

#[test]
fn normalized_quartic_survives_a_zero_bound_equality_factor() {
    use akita_gpu_prover::EqSumcheck;
    let gpu = Gpu::new().unwrap();
    let digits: Vec<_> = (0..512).map(|i| (i % 8) as i8 - 4).collect();
    let dense: Vec<_> = digits.iter().map(|&x| F::from_i64(i64::from(x))).collect();
    let mut tau: Vec<_> = (0..9).map(value).collect();
    tau[0] = F::zero();
    let terms = vec![
        Term::new(F::one(), &[0, 0, 0, 0]).unwrap(),
        Term::new(F::one(), &[0]).unwrap(),
    ];
    let polynomial = |x: F| x * x * x * x + x;
    let mut claim = (0..512)
        .map(|i| polynomial(dense[i]) * eq_at(&tau, i))
        .sum();
    let kernel = Sumcheck::new(&gpu, vec![gpu.digits(&digits).unwrap()], terms).unwrap();
    let mut kernel = EqSumcheck::new(kernel, &tau).unwrap();
    let mut point = vec![];
    for (round, &t) in tau.iter().enumerate() {
        let q = kernel.round_polynomial(round, claim).unwrap();
        let r = if round == 0 {
            F::one()
        } else {
            value(round + 23)
        };
        // eq(tau[0],r[0]) = 0. Later normalized claims still have meaning.
        claim = q.evaluate_from_claim(claim, t, r);
        kernel.bind_challenge(round, r).unwrap();
        point.push(r);
    }
    kernel.finish().unwrap();
    assert_eq!(claim, polynomial(evaluate(&dense, &point)));
    assert_eq!(claim, kernel.terminal_expression().unwrap());
}

// Compatibility exists only in tests; production does not depend on Akita's
// backend interfaces or concrete prover implementation.
fn native_error(e: Error) -> akita_error::AkitaError {
    akita_error::AkitaError::InvalidInput(e.to_string())
}
struct NativeSumcheck<'a> {
    kernel: Sumcheck<'a>,
    claim: F,
}
impl akita_sumcheck::SumcheckKernel<F> for NativeSumcheck<'_> {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }
    fn degree_bound(&self) -> usize {
        self.kernel.degree()
    }
    fn input_claim(&self) -> F {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        r: usize,
        c: F,
    ) -> Result<jolt_poly::UnivariatePoly<F>, akita_error::AkitaError> {
        self.kernel.prove_round(None, r, c).map_err(native_error)
    }
    fn bind_challenge(&mut self, r: usize, c: F) -> Result<(), akita_error::AkitaError> {
        if r != self.kernel.point().len() {
            return Err(akita_error::AkitaError::InvalidProof);
        }
        self.kernel.bind_challenge(c).map_err(native_error)
    }
    fn finish(&mut self) -> Result<(), akita_error::AkitaError> {
        self.kernel
            .terminal_values()
            .map(|_| ())
            .map_err(native_error)
    }
}
struct NativeEq<'a> {
    kernel: akita_gpu_prover::EqSumcheck<'a>,
    claim: F,
}
impl akita_sumcheck::EqFactoredSumcheckKernel<F> for NativeEq<'_> {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }
    fn degree_bound(&self) -> usize {
        self.kernel.degree()
    }
    fn input_claim(&self) -> F {
        self.claim
    }
    fn current_tau(&self) -> F {
        self.kernel.current_tau()
    }
    fn round_polynomial(
        &mut self,
        r: usize,
        c: F,
    ) -> Result<jolt_poly::OmittedConstantPoly<F>, akita_error::AkitaError> {
        self.kernel.round_polynomial(r, c).map_err(native_error)
    }
    fn bind_challenge(&mut self, r: usize, c: F) -> Result<(), akita_error::AkitaError> {
        self.kernel.bind_challenge(r, c).map_err(native_error)
    }
    fn finish(&mut self) -> Result<(), akita_error::AkitaError> {
        self.kernel.finish().map_err(native_error)
    }
}

fn ring_reference(
    matrix: &[F],
    digits: &[i8],
    degree: usize,
    rows: usize,
    columns: usize,
) -> Vec<F> {
    let mut out = vec![F::zero(); digits.len() / (degree * columns) * rows * degree];
    for (block, source) in digits.chunks_exact(degree * columns).enumerate() {
        for row in 0..rows {
            for column in 0..columns {
                for a in 0..degree {
                    for b in 0..degree {
                        let value = matrix[(row * columns + column) * degree + a]
                            * F::from_i64(i64::from(source[column * degree + b]));
                        let at = (block * rows + row) * degree + (a + b) % degree;
                        out[at] += if a + b < degree { value } else { -value };
                    }
                }
            }
        }
    }
    out
}
#[test]
fn both_commitment_stages_keep_batched_images_and_native_digit_planes_on_device() {
    let gpu = Gpu::new().unwrap();
    let (da, db, blocks, columns, rows, depth) = (16, 8, 4, 3, 2, 65);
    let matrix: Vec<_> = (0..rows * columns * da).map(value).collect();
    let digits: Vec<_> = (0..blocks * columns * da)
        .map(|i| (i % 16) as i8 - 8)
        .collect();
    let outer_columns = blocks * rows * (da / db) * depth;
    let b: Vec<_> = (0..2 * outer_columns * db)
        .map(|i| value(i + 413))
        .collect();
    let akey = gpu.ring_key(&matrix, rows, columns, da).unwrap();
    let bkey = gpu.ring_key(&b, 2, outer_columns, db).unwrap();
    gpu.reset_metrics();
    let committed = gpu
        .commit(&gpu.digits(&digits).unwrap(), &akey, &bkey, 2, depth)
        .unwrap();
    // Only one failure flag, not the inner image or the decomposed digits.
    assert_eq!(gpu.metrics().host_inspected_bytes, 4);
    let expected = ring_reference(&matrix, &digits, da, rows, columns);
    assert_eq!(gpu.public_values(&committed.images).unwrap(), expected);
    let mut reference = vec![0i8; expected.len() * depth];
    let modulus = u128::MAX - 0xffffa7f6;
    for (i, x) in expected.iter().enumerate() {
        let v = x.to_canonical_u128();
        let mut signed = if v > modulus / 2 {
            -(modulus.wrapping_sub(v) as i128)
        } else {
            v as i128
        };
        for d in 0..depth {
            let digit = ((signed + 2).rem_euclid(4) - 2) as i8;
            reference[((i / db) * depth + d) * db + i % db] = digit;
            signed = (signed - i128::from(digit)) / 4;
        }
        assert_eq!(signed, 0);
    }
    assert_eq!(
        gpu.public_values(&committed.digits).unwrap(),
        reference
            .iter()
            .map(|&d| F::from_i64(i64::from(d)))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        gpu.public_values(&committed.root).unwrap(),
        ring_reference(&b, &reference, db, 2, outer_columns)
    );
}

#[test]
fn model_projection_execution_and_reverse_sumcheck_share_gpu_values() {
    let gpu = Gpu::new().unwrap();
    let (rows, input_width, output_width, bits) = (8, 16, 8, 6);
    let input: Vec<i32> = (0..rows * input_width)
        .map(|i| (i as i32 % 31) - 15)
        .collect();
    let weights: Vec<i32> = (0..output_width * input_width)
        .map(|i| ((i * 7) as i32 % 47) - 23)
        .collect();
    let bias: Vec<_> = (0..output_width).map(|i| i as i32 - 4).collect();
    let x = gpu.integers(&input).unwrap();
    let w = gpu.integers(&weights).unwrap();
    let b = gpu.integers(&bias).unwrap();
    let trace = gpu.project(&x, &w, &b, rows, bits).unwrap();
    let mut expected = vec![];
    let mut rem = vec![];
    for row in 0..rows {
        for out in 0..output_width {
            let raw = (0..input_width)
                .map(|k| {
                    i128::from(input[row * input_width + k])
                        * i128::from(weights[out * input_width + k])
                })
                .sum::<i128>()
                + (i128::from(bias[out]) << bits);
            expected.push(F::from_i64((raw >> bits) as i64));
            rem.push(F::from_u64((raw & ((1 << bits) - 1)) as u64));
        }
    }
    assert_eq!(gpu.public_values(&trace.output).unwrap(), expected);
    assert_eq!(gpu.public_values(&trace.remainder).unwrap(), rem);
    let point: Vec<_> = (0..6).map(|i| value(i + 907)).collect();
    let claim = evaluate(&expected, &point);
    let mut reduction = gpu
        .projection_sumcheck(&x, &w, &b, &trace, &point, claim)
        .unwrap();
    assert_eq!(reduction.remainder, evaluate(&rem, &point));
    let instance = SingleInstance {
        input_claim: reduction.claim,
        rounds: 4,
        degree: 2,
        format: SingleFormat::Compressed,
    };
    let tag = protocol_tag(b"gpu-projection-test");
    let statement = [29u8; 32];
    let mut prover = prover_transcript::<Keccak>(&tag, &statement);
    let (proof, result) = prove_single(&mut reduction.kernel, &instance, &mut prover).unwrap();
    let terminal = reduction.kernel.terminal_values().unwrap();
    let input_point = [result.challenges.clone(), reduction.token_point].concat();
    let input_field: Vec<_> = input.iter().map(|&x| F::from_i64(i64::from(x))).collect();
    let weight_field: Vec<_> = weights.iter().map(|&x| F::from_i64(i64::from(x))).collect();
    let weight_point = [result.challenges.clone(), point[..3].to_vec()].concat();
    assert_eq!(terminal[0], evaluate(&input_field, &input_point));
    assert_eq!(terminal[1], evaluate(&weight_field, &weight_point));
    assert_eq!(terminal[0] * terminal[1], result.output_claim);
    let mut verifier = verifier_transcript::<Keccak>(&tag, &statement, prover.narg_string());
    assert_eq!(
        verify_single(&instance, &proof, &mut verifier).unwrap(),
        result
    );
    // A reference-range remainder still needs authentication, beyond this test.
    let huge = gpu.integers(&[i32::MAX; 8]).unwrap();
    let cancel = gpu
        .integers(&[
            i32::MAX,
            i32::MAX,
            i32::MAX,
            i32::MAX,
            -i32::MAX,
            -i32::MAX,
            -i32::MAX,
            -i32::MAX,
        ])
        .unwrap();
    let projected = gpu
        .project(&huge, &cancel, &gpu.integers(&[7]).unwrap(), 1, 4)
        .unwrap();
    assert_eq!(
        gpu.public_values(&projected.output).unwrap(),
        vec![F::from_u64(7)]
    );
    assert!(gpu
        .project(&huge, &huge, &gpu.integers(&[0]).unwrap(), 1, 4)
        .is_err());
}

fn prove_prepared(
    mut kernel: Sumcheck<'_>,
    claim: F,
) -> (jolt_sumcheck::SingleReduction<F>, Vec<F>) {
    let tag = protocol_tag(b"gpu-prepared-arithmetic");
    let statement = [47u8; 32];
    let instance = SingleInstance {
        input_claim: claim,
        rounds: kernel.num_rounds(),
        degree: kernel.degree(),
        format: SingleFormat::Compressed,
    };
    let mut prover = prover_transcript::<Keccak>(&tag, &statement);
    let (proof, result) = prove_single(&mut kernel, &instance, &mut prover).unwrap();
    assert_eq!(kernel.terminal_expression().unwrap(), result.output_claim);
    let mut verifier = verifier_transcript::<Keccak>(&tag, &statement, prover.narg_string());
    assert_eq!(
        verify_single(&instance, &proof, &mut verifier).unwrap(),
        result
    );
    let values = kernel.terminal_values().unwrap();
    (result, values)
}

#[test]
fn radix_witness_proves_reconstruction_booleanity_and_row_sums() {
    let gpu = Gpu::new().unwrap();
    for bits in [1u32, 3, 4, 7, 8, 9, 12, 16, 17, 20, 31, 32] {
        let values: Vec<i32> = (0..32)
            .map(|i| {
                if bits == 32 {
                    if i % 2 == 0 {
                        i32::MIN + i
                    } else {
                        i32::MAX - i
                    }
                } else {
                    ((i as i64 * 17) % (1i64 << bits) - (1i64 << (bits - 1))) as i32
                }
            })
            .collect();
        let source = gpu.integers(&values).unwrap();
        let witness = gpu.range_onehot(&source, bits, true).unwrap();
        assert_eq!(
            witness.onehot.allocated_bytes(),
            values.len() * witness.chunks
        );
        let point: Vec<_> = (0..5).map(|i| value(i + 1531)).collect();
        let spot: Vec<_> = (0..witness.onehot.len().ilog2())
            .map(|i| value(i as usize + 1741))
            .collect();
        let claim = evaluate(
            &values
                .iter()
                .map(|&v| F::from_i64(i64::from(v)))
                .collect::<Vec<_>>(),
            &point,
        );
        let prepared = gpu
            .range_sumcheck(
                &witness,
                &point,
                claim,
                &spot,
                [value(1913), value(1949), value(1999)],
            )
            .unwrap();
        prove_prepared(prepared.kernel, prepared.claim);
        let mut bad = gpu
            .range_sumcheck(
                &witness,
                &point,
                claim + F::one(),
                &spot,
                [value(1913), value(1949), value(1999)],
            )
            .unwrap();
        assert!(bad.kernel.prove_round(None, 0, bad.claim).is_err());
    }
    assert!(gpu
        .range_onehot(&gpu.integers(&[8]).unwrap(), 4, true)
        .is_err());
}
#[test]
fn gated_and_plain_mlp_execute_and_generate_reverse_relations_without_host_tensors() {
    use akita_gpu_prover::{Affine, MlpWeights};
    let gpu = Gpu::new().unwrap();
    let (rows, width, hidden, bits) = (4, 8, 16, 4);
    let input: Vec<i32> = (0..rows * width).map(|i| (i as i32 % 17) - 8).collect();
    let up: Vec<i32> = (0..hidden * width).map(|i| (i as i32 % 7) - 3).collect();
    let gate: Vec<i32> = (0..hidden * width)
        .map(|i| ((i * 3) as i32 % 9) - 4)
        .collect();
    let down: Vec<i32> = (0..width * hidden).map(|i| (i as i32 % 5) - 2).collect();
    let table: Vec<i32> = (0..16).map(|i| -(i % 3)).collect();
    let project = |x: &[i32], w: &[i32], n: usize, m: usize| -> Vec<i32> {
        (0..rows * m)
            .map(|i| {
                ((0..n)
                    .map(|k| i128::from(x[(i / m) * n + k]) * i128::from(w[(i % m) * n + k]))
                    .sum::<i128>()
                    >> bits) as i32
            })
            .collect()
    };
    let affine = |w: &[i32], n| Affine {
        weights: gpu.integers(w).unwrap(),
        bias: gpu.integers(&vec![0; n]).unwrap(),
    };
    for gated in [false, true] {
        let weights = MlpWeights {
            up: affine(&up, hidden),
            gate: gated.then(|| affine(&gate, hidden)),
            down: affine(&down, width),
            table: gpu.integers(&table).unwrap(),
            lower: -8,
        };
        let x = gpu.integers(&input).unwrap();
        let trace = gpu.mlp(&x, rows, bits, &weights).unwrap();
        let up_ref = project(&input, &up, width, hidden);
        let gate_ref = if gated {
            project(&input, &gate, width, hidden)
        } else {
            up_ref.clone()
        };
        let activated: Vec<_> = gate_ref
            .iter()
            .map(|&x| x.max(0) + table[(i64::from(x) + 8).clamp(0, 15) as usize])
            .collect();
        let product: Vec<_> = activated
            .iter()
            .zip(&up_ref)
            .map(|(&a, &u)| {
                if gated {
                    ((i64::from(a) * i64::from(u)) >> bits) as i32
                } else {
                    a
                }
            })
            .collect();
        let expected = project(&product, &down, hidden, width);
        assert_eq!(
            gpu.public_values(&trace.output.output).unwrap(),
            expected
                .iter()
                .map(|&x| F::from_i64(i64::from(x)))
                .collect::<Vec<_>>()
        );
        let point: Vec<_> = (0..6).map(|i| value(i + 2309)).collect();
        let spot: Vec<_> = (0..6).map(|i| value(i + 2423)).collect();
        let claim = evaluate(
            &activated
                .iter()
                .zip(&up_ref)
                .map(|(&a, &u)| {
                    F::from_i64(i64::from(a))
                        * if gated {
                            F::from_i64(i64::from(u))
                        } else {
                            F::one()
                        }
                })
                .collect::<Vec<_>>(),
            &point,
        );
        let kernel = gpu
            .activation_sumcheck(
                &trace.activated,
                &point,
                &spot,
                [value(2557), value(2617), value(2659), value(2711)],
                gated.then_some(&trace.up.output),
            )
            .unwrap();
        prove_prepared(kernel, claim);
        // These are arithmetic reductions. Public-table membership, integer
        // ranges and the remaining PCS openings must still close the claims.
    }
}

#[test]
fn matrix_acceleration_is_exact_across_slabs_padding_and_full_i32_cancellation() {
    let gpu = Gpu::new().unwrap();
    for (rows, width, outputs, bits, full) in [
        (3, 257, 9, 30, false),
        (9, 1024, 17, 16, false),
        (5, 258, 7, 0, true),
    ] {
        let input: Vec<i32> = (0..rows * width)
            .map(|i| {
                if full {
                    i32::MAX
                } else {
                    (value(i + 37).to_canonical_u128() as i32) >> 13
                }
            })
            .collect();
        let weights: Vec<i32> = (0..outputs * width)
            .map(|i| {
                if full {
                    if i % width < width / 2 {
                        i32::MAX
                    } else {
                        -i32::MAX
                    }
                } else {
                    (value(i + 53).to_canonical_u128() as i32) >> 13
                }
            })
            .collect();
        let bias: Vec<i32> = (0..outputs).map(|i| i as i32 - 4).collect();
        let traced = gpu
            .project(
                &gpu.integers(&input).unwrap(),
                &gpu.integers(&weights).unwrap(),
                &gpu.integers(&bias).unwrap(),
                rows,
                bits,
            )
            .unwrap();
        let mut expected = vec![];
        let mut remainder = vec![];
        for row in 0..rows {
            for out in 0..outputs {
                let raw = (0..width)
                    .map(|i| {
                        i128::from(input[row * width + i]) * i128::from(weights[out * width + i])
                    })
                    .sum::<i128>()
                    + (i128::from(bias[out]) << bits);
                expected.push(F::from_i64(i32::try_from(raw >> bits).unwrap() as i64));
                remainder.push(F::from_u64((raw & ((1 << bits) - 1)) as u64));
            }
        }
        assert_eq!(gpu.public_values(&traced.output).unwrap(), expected);
        assert_eq!(gpu.public_values(&traced.remainder).unwrap(), remainder);
    }
}
#[test]
fn real_model_widths_have_canonical_padding_in_reverse_relations() {
    let gpu = Gpu::new().unwrap();
    let (rows, width, outputs) = (3, 7, 11);
    let input: Vec<i32> = (0..rows * width).map(|i| i as i32 - 10).collect();
    let weights: Vec<i32> = (0..outputs * width).map(|i| (i % 9) as i32 - 4).collect();
    let bias: Vec<i32> = (0..outputs).map(|i| (i % 3) as i32 - 1).collect();
    let x = gpu.integers(&input).unwrap();
    let w = gpu.integers(&weights).unwrap();
    let b = gpu.integers(&bias).unwrap();
    let trace = gpu.project(&x, &w, &b, rows, 4).unwrap();
    let padded = gpu.pad(&trace.output, rows, outputs).unwrap();
    let point: Vec<_> = (0..6).map(|i| value(i + 2903)).collect();
    let value = gpu
        .public_values(&gpu.contract(&padded, 1, &point).unwrap())
        .unwrap()[0];
    let prepared = gpu
        .projection_sumcheck(&x, &w, &b, &trace, &point, value)
        .unwrap();
    prove_prepared(prepared.kernel, prepared.claim);
    let mask = gpu.shape_mask(rows, outputs).unwrap();
    let reference: Vec<_> = (0..64)
        .map(|i| {
            if i / 16 < rows && i % 16 < outputs {
                F::one()
            } else {
                F::zero()
            }
        })
        .collect();
    check(
        &gpu,
        vec![mask],
        &[reference],
        &[Term::new(F::one(), &[0]).unwrap()],
        false,
    );
}

#[test]
fn integer_normalization_matches_exact_reference_including_negative_means() {
    use akita_gpu_prover::Normalization;
    let gpu = Gpu::new().unwrap();
    let (rows, bits, eps) = (3, 16, 7u64);
    for width in [7usize, 128, 1024] {
        for centered in [false, true] {
            let input: Vec<i32> = (0..rows * width)
                .map(|i| {
                    if i < width {
                        -(i as i32 % 31) - 10
                    } else if i % 2 == 0 {
                        i32::MIN + 3
                    } else {
                        i32::MAX - 5
                    }
                })
                .collect();
            let gain: Vec<i32> = (0..width).map(|i| 65536 + i as i32 % 17).collect();
            let bias = vec![-3; width];
            let trace = gpu
                .normalize(
                    &gpu.integers(&input).unwrap(),
                    rows,
                    bits,
                    &Normalization {
                        gain: gpu.integers(&gain).unwrap(),
                        bias: gpu.integers(&bias).unwrap(),
                        epsilon: eps,
                        centered,
                    },
                )
                .unwrap();
            let mut y = vec![];
            let mut q = vec![];
            let mut dr = vec![];
            let mut sr = vec![];
            let mut stats = vec![];
            for row in input.chunks_exact(width) {
                let n = width as i128;
                let sum = if centered {
                    row.iter().map(|&x| i128::from(x)).sum()
                } else {
                    0
                };
                let mean = sum.div_euclid(n);
                let mr = sum.rem_euclid(n);
                let square = row
                    .iter()
                    .map(|&x| (i128::from(x) - mean).pow(2))
                    .sum::<i128>();
                let var = square / n + i128::from(eps);
                let vr = square % n;
                let root = var.isqrt();
                let error = var - root * root;
                stats.extend(
                    [
                        var,
                        vr,
                        n - 1 - vr,
                        root,
                        error,
                        2 * root - error,
                        mean,
                        mr,
                        n - 1 - mr,
                    ]
                    .map(F::from_i128),
                );
                for (i, &x) in row.iter().enumerate() {
                    let raw = (i128::from(x) - mean) << bits;
                    let quotient = raw.div_euclid(root);
                    let product = quotient * i128::from(gain[i]);
                    y.push(F::from_i128((product >> bits) + i128::from(bias[i])));
                    q.push(F::from_i128(quotient));
                    dr.push(F::from_i128(raw - quotient * root));
                    sr.push(F::from_i128(product & ((1 << bits) - 1)));
                }
            }
            assert_eq!(gpu.public_values(&trace.output).unwrap(), y);
            assert_eq!(gpu.public_values(&trace.quotient).unwrap(), q);
            assert_eq!(gpu.public_values(&trace.division_remainder).unwrap(), dr);
            assert_eq!(gpu.public_values(&trace.scale_remainder).unwrap(), sr);
            assert_eq!(gpu.public_values(&trace.statistics).unwrap(), stats);
        }
    }
}
#[test]
fn wide_integer_ranges_and_partial_nibbles_reject_invalid_onehot_addresses() {
    use akita_gpu_prover::RangeWitness;
    let gpu = Gpu::new().unwrap();
    for bits in [33u32, 63, 64, 65, 96] {
        let bound = 1i128 << (bits - 1);
        let values = [-bound, -bound + 1, -1, 0, 1, 7, bound - 2, bound - 1].map(F::from_i128);
        let source = gpu.fields(&values).unwrap();
        let witness = gpu.range_onehot(&source, bits, true).unwrap();
        let point: Vec<_> = (0..3).map(|i| value(i + 3119)).collect();
        let spot: Vec<_> = (0..witness.onehot.len().ilog2())
            .map(|i| value(i as usize + 3251))
            .collect();
        let prepared = gpu
            .range_sumcheck(
                &witness,
                &point,
                evaluate(&values, &point),
                &spot,
                [value(3319), value(3371), value(3407)],
            )
            .unwrap();
        prove_prepared(prepared.kernel, prepared.claim);
    }
    let bad = RangeWitness {
        onehot: gpu.one_hot(&[8]).unwrap(),
        bits: 1,
        signed: false,
        cells: 1,
        chunks: 1,
    };
    let spot: Vec<_> = (0..4).map(|i| value(i + 3491)).collect();
    let mut prepared = gpu
        .range_sumcheck(
            &bad,
            &[],
            F::from_u64(8),
            &spot,
            [value(3527), value(3557), value(3583)],
        )
        .unwrap();
    assert!(prepared
        .kernel
        .prove_round(None, 0, prepared.claim)
        .is_err());
}

#[test]
fn repeated_features_and_row_statistics_fold_only_their_unique_storage() {
    let gpu = Gpu::new().unwrap();
    let (rows, width) = (32, 8);
    let features: Vec<_> = (0..width).map(|i| i as i32 - 4).collect();
    let stats: Vec<_> = (0..rows).map(|i| value(i + 3701)).collect();
    let feature = gpu
        .repeat_columns(&gpu.integers(&features).unwrap(), rows)
        .unwrap();
    let stat = gpu
        .repeat_rows(&gpu.fields(&stats).unwrap(), width)
        .unwrap();
    assert_eq!(feature.allocated_bytes(), width * 4);
    assert_eq!(stat.allocated_bytes(), rows * 16);
    let point: Vec<_> = (0..8).map(|i| value(i + 3803)).collect();
    let reference = vec![
        (0..rows * width)
            .map(|i| F::from_i64(i64::from(features[i % width])))
            .collect(),
        (0..rows * width).map(|i| stats[i / width]).collect(),
        (0..rows * width).map(|i| eq_at(&point, i)).collect(),
    ];
    check(
        &gpu,
        vec![feature, stat, gpu.equality(&point).unwrap()],
        &reference,
        &[
            Term::new(F::one(), &[0, 1]).unwrap(),
            Term::new(F::one(), &[0, 0, 2]).unwrap(),
        ],
        false,
    );
    let constant = gpu
        .repeat_columns(&gpu.integers(&[-7]).unwrap(), 256)
        .unwrap();
    check(
        &gpu,
        vec![constant],
        &[vec![F::from_i64(-7); 256]],
        &[Term::new(F::one(), &[0, 0]).unwrap()],
        false,
    );
}

#[test]
fn normalization_reverse_proves_cell_and_row_identities_without_broadcast_arrays() {
    use akita_gpu_prover::Normalization;
    let gpu = Gpu::new().unwrap();
    let (rows, width, bits) = (4, 7, 16);
    let input = gpu
        .integers(
            &(0..rows * width)
                .map(|i| (i as i32 * 17 % 73) - 51)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    for centered in [false, true] {
        let p = Normalization {
            gain: gpu.integers(&vec![65536; width]).unwrap(),
            bias: gpu.integers(&vec![-1; width]).unwrap(),
            epsilon: 7,
            centered,
        };
        let mut trace = gpu.normalize(&input, rows, bits, &p).unwrap();
        let point: Vec<_> = (0..5).map(|i| value(i + 3911)).collect();
        let spot: Vec<_> = (0..5).map(|i| value(i + 4001)).collect();
        let y = gpu.pad(&trace.output, rows, width).unwrap();
        let claim = gpu
            .public_values(&gpu.contract(&y, 1, &point).unwrap())
            .unwrap()[0];
        prove_prepared(
            gpu.normalization_sumcheck(&input, &trace, &p, &point, &spot, value(4093))
                .unwrap(),
            claim,
        );
        let row_point: Vec<_> = (0..2).map(|i| value(i + 4201)).collect();
        prove_prepared(
            gpu.normalization_moments(&input, &trace, &p, &row_point, [value(4217), value(4253)])
                .unwrap(),
            F::zero(),
        );
        let root = gpu.normalization_statistic(&trace, 3).unwrap();
        let root_range = gpu.range_onehot(&root, 33, false).unwrap();
        assert!(root_range.onehot.allocated_bytes() < 1024);
        let mut stats = gpu.public_values(&trace.statistics).unwrap();
        stats[0] += F::one();
        trace.statistics = gpu.fields(&stats).unwrap();
        let mut bad = gpu
            .normalization_moments(&input, &trace, &p, &row_point, [value(4217), value(4253)])
            .unwrap();
        assert!(bad.prove_round(None, 0, F::zero()).is_err());
    }
}
#[test]
fn two_projection_claims_share_one_input_sumcheck_without_intermediate_commitment() {
    use akita_gpu_prover::ProjectionClaim;
    let gpu = Gpu::new().unwrap();
    let (rows, width, bits) = (3, 7, 4);
    let x = gpu
        .integers(&(0..rows * width).map(|i| i as i32 - 9).collect::<Vec<_>>())
        .unwrap();
    let a = gpu
        .integers(
            &(0..5 * width)
                .map(|i| (i % 11) as i32 - 5)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let b = gpu
        .integers(
            &(0..11 * width)
                .map(|i| (i % 7) as i32 - 3)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let ba = gpu.integers(&[0; 5]).unwrap();
    let bb = gpu.integers(&[0; 11]).unwrap();
    let ta = gpu.project(&x, &a, &ba, rows, bits).unwrap();
    let tb = gpu.project(&x, &b, &bb, rows, bits).unwrap();
    let token: Vec<_> = (0..2).map(|i| value(i + 4307)).collect();
    let pa = [
        (0..3).map(|i| value(i + 4357)).collect::<Vec<_>>(),
        token.clone(),
    ]
    .concat();
    let pb = [
        (0..4).map(|i| value(i + 4397)).collect::<Vec<_>>(),
        token.clone(),
    ]
    .concat();
    let evaluate = |trace: &akita_gpu_prover::Projected, point: &[F]| {
        gpu.public_values(
            &gpu.contract(
                &gpu.pad(&trace.output, rows, trace.width).unwrap(),
                1,
                point,
            )
            .unwrap(),
        )
        .unwrap()[0]
    };
    let prepared = gpu
        .projection_pair(
            &x,
            ProjectionClaim {
                weights: &a,
                bias: &ba,
                trace: &ta,
                point: &pa,
                value: evaluate(&ta, &pa),
            },
            ProjectionClaim {
                weights: &b,
                bias: &bb,
                trace: &tb,
                point: &pb,
                value: evaluate(&tb, &pb),
            },
            [value(4421), value(4447)],
        )
        .unwrap();
    let (reduced, values) = prove_prepared(prepared.kernel, prepared.claim);
    let input_point = [reduced.challenges, token].concat();
    assert_eq!(
        values[0],
        gpu.public_values(
            &gpu.contract(&gpu.pad(&x, rows, width).unwrap(), 1, &input_point)
                .unwrap()
        )
        .unwrap()[0]
    );
}

#[test]
fn causal_attention_tile_preserves_exact_scores_softmax_and_weighted_values() {
    use akita_gpu_prover::AttentionParameters;
    let gpu = Gpu::new().unwrap();
    let (tokens, start, rows, channels, values) = (32, 16, 8, 7, 5);
    let q: Vec<i32> = (0..tokens * channels)
        .map(|i| (i * 7 % 31) as i32 - 15)
        .collect();
    let k: Vec<i32> = (0..tokens * channels)
        .map(|i| (i * 11 % 37) as i32 - 18)
        .collect();
    let v: Vec<i32> = (0..tokens * values)
        .map(|i| (i * 17 % 41) as i32 - 20)
        .collect();
    let sums = [64, 48, 36, 27, 20, 15, 11, 8, 6, 4, 3, 2, 1, 0, 0, 0];
    let tables = gpu.softmax_tables(&sums, &sums, 64).unwrap();
    let mut trace = gpu
        .attention_tile(
            &gpu.integers(&q).unwrap(),
            &gpu.integers(&k).unwrap(),
            &gpu.integers(&v).unwrap(),
            AttentionParameters {
                tokens,
                query_start: start,
                query_rows: rows,
                channels,
                value_width: values,
                bits: 6,
                score_shift: 5,
                score_factor: 3,
                causal: true,
            },
            &tables,
        )
        .unwrap();
    let keys = start + rows;
    let mut score = vec![];
    let mut probabilities = vec![];
    let mut addresses = vec![];
    let mut stats = vec![];
    let mut expected = vec![];
    for local in 0..rows {
        let global = start + local;
        let row: Vec<_> = (0..keys)
            .map(|key| {
                (((0..channels)
                    .map(|d| {
                        i128::from(q[global * channels + d]) * i128::from(k[key * channels + d])
                    })
                    .sum::<i128>()
                    * 3)
                    >> 5) as i32
            })
            .collect();
        let (mut lo, mut hi) = (
            i64::from(*row[..=global].iter().max().unwrap()),
            i64::from(*row[..=global].iter().max().unwrap()) + 15,
        );
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let sum = row[..=global]
                .iter()
                .map(|&x| i64::from(sums[(mid - i64::from(x)).min(15) as usize]))
                .sum::<i64>();
            if sum <= 64 {
                hi = mid
            } else {
                lo = mid + 1
            }
        }
        let mut p = vec![0i32; keys];
        let mut current = 0i64;
        let mut previous = 0i64;
        for key in 0..keys {
            let diff = lo - i64::from(row[key]);
            let index = if key <= global {
                diff.min(15) as usize
            } else {
                0
            };
            addresses.push(F::from_u64(index as u64));
            if key <= global {
                p[key] = sums[index];
                current += i64::from(sums[index]);
                previous += if diff == 0 {
                    65
                } else {
                    i64::from(sums[(diff - 1).min(15) as usize])
                };
            }
        }
        stats.extend([
            F::from_i64(lo),
            F::from_i64(64 - current),
            F::from_i64(previous - 65),
        ]);
        for d in 0..values {
            expected.push(F::from_i64(
                (0..keys)
                    .map(|key| i64::from(p[key]) * i64::from(v[key * values + d]))
                    .sum::<i64>()
                    >> 6,
            ));
        }
        score.extend(row.into_iter().map(|x| F::from_i64(i64::from(x))));
        probabilities.extend(p.into_iter().map(|x| F::from_i64(i64::from(x))));
    }
    assert_eq!(gpu.public_values(&trace.score.output).unwrap(), score);
    assert_eq!(
        gpu.public_values(&trace.softmax.probabilities).unwrap(),
        probabilities
    );
    assert_eq!(
        gpu.public_values(&trace.softmax.addresses).unwrap(),
        addresses
    );
    assert_eq!(gpu.public_values(&trace.softmax.statistics).unwrap(), stats);
    assert_eq!(gpu.public_values(&trace.output.output).unwrap(), expected);
    let point: Vec<_> = (0..8).map(|i| value(i + 4517)).collect();
    let spot: Vec<_> = (0..8).map(|i| value(i + 4603)).collect();
    let mix = [value(4651), value(4663), value(4679), value(4691)];
    let padded = gpu.pad(&trace.softmax.probabilities, rows, keys).unwrap();
    let claim = gpu
        .public_values(&gpu.contract(&padded, 1, &point).unwrap())
        .unwrap()[0];
    let witness = gpu.softmax_witness(&trace.softmax, &tables).unwrap();
    prove_prepared(
        gpu.softmax_sumcheck(&trace.softmax, &witness, &tables, &point, &spot, mix)
            .unwrap(),
        claim,
    );
    let excess = gpu.range_onehot(&witness.excess, 33, false).unwrap();
    assert_eq!(excess.onehot.allocated_bytes(), witness.excess.len() * 16);
    let mut changed = stats;
    changed[1] += F::one();
    trace.softmax.statistics = gpu.fields(&changed).unwrap();
    let mut bad = gpu
        .softmax_sumcheck(&trace.softmax, &witness, &tables, &point, &spot, mix)
        .unwrap();
    assert!(bad.prove_round(None, 0, claim).is_err());
}
#[test]
fn scaled_projection_keeps_wide_remainders_exact() {
    let gpu = Gpu::new().unwrap();
    let (rows, width, outputs, shift, factor) = (3, 257, 9, 37, 181);
    let x: Vec<i32> = (0..rows * width)
        .map(|i| (value(i + 53).to_canonical_u128() as i32) >> 13)
        .collect();
    let w: Vec<i32> = (0..outputs * width)
        .map(|i| (value(i + 71).to_canonical_u128() as i32) >> 13)
        .collect();
    let b: Vec<i32> = (0..outputs).map(|i| i as i32 - 4).collect();
    let trace = gpu
        .project_scaled(
            &gpu.integers(&x).unwrap(),
            &gpu.integers(&w).unwrap(),
            &gpu.integers(&b).unwrap(),
            rows,
            [shift, factor],
        )
        .unwrap();
    let mut output = vec![];
    let mut remainder = vec![];
    for row in 0..rows {
        for out in 0..outputs {
            let raw = (0..width)
                .map(|i| i128::from(x[row * width + i]) * i128::from(w[out * width + i]))
                .sum::<i128>()
                * i128::from(factor)
                + (i128::from(b[out]) << shift);
            output.push(F::from_i128(raw >> shift));
            remainder.push(F::from_i128(raw & ((1i128 << shift) - 1)));
        }
    }
    assert_eq!(gpu.public_values(&trace.output).unwrap(), output);
    assert_eq!(gpu.public_values(&trace.remainder).unwrap(), remainder);
}

#[test]
fn fused_commit_handles_multiple_column_and_output_row_tiles() {
    let gpu = Gpu::new().unwrap();
    let (degree, rows, columns, blocks) = (16, 7, 35, 3);
    let matrix: Vec<_> = (0..rows * columns * degree)
        .map(|i| value(i + 4733))
        .collect();
    let digits: Vec<i8> = (0..blocks * columns * degree)
        .map(|i| ((i * 71) % 256) as u8 as i8)
        .collect();
    let key = gpu.ring_key(&matrix, rows, columns, degree).unwrap();
    assert_eq!(
        gpu.public_values(
            &gpu.inner_commit(&key, &gpu.digits(&digits).unwrap())
                .unwrap()
        )
        .unwrap(),
        ring_reference(&matrix, &digits, degree, rows, columns)
    );
}
#[test]
fn public_embedding_and_rotary_reverse_need_no_intermediate_commitment() {
    let gpu = Gpu::new().unwrap();
    let (rows, width, bits) = (4, 8, 5);
    let table: Vec<i32> = (0..17 * width).map(|i| i as i32 - 64).collect();
    let tokens = [0u32, 16, 7, 3];
    let input = gpu
        .embedding(&gpu.integers(&table).unwrap(), &tokens, width)
        .unwrap();
    let reference: Vec<i32> = tokens
        .iter()
        .flat_map(|&t| {
            table[t as usize * width..(t as usize + 1) * width]
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(
        gpu.public_values(&input).unwrap(),
        reference
            .iter()
            .map(|&x| F::from_i64(i64::from(x)))
            .collect::<Vec<_>>()
    );
    let cos: Vec<i32> = (0..rows * width / 2).map(|i| 32 - i as i32 % 5).collect();
    let sin: Vec<i32> = (0..rows * width / 2).map(|i| i as i32 % 7 - 3).collect();
    let trace = gpu
        .rotary(
            &input,
            &gpu.integers(&cos).unwrap(),
            &gpu.integers(&sin).unwrap(),
            rows,
            bits,
        )
        .unwrap();
    let expected: Vec<F> = (0..rows * width)
        .map(|i| {
            let at = (i / width) * (width / 2) + i % (width / 2);
            let sign = if i % width < width / 2 { -1 } else { 1 };
            F::from_i128(
                (i128::from(reference[i]) * i128::from(cos[at])
                    + sign * i128::from(reference[i ^ (width / 2)]) * i128::from(sin[at]))
                    >> bits,
            )
        })
        .collect();
    assert_eq!(gpu.public_values(&trace.output.output).unwrap(), expected);
    let point: Vec<_> = (0..5).map(|i| value(i + 4801)).collect();
    let prepared = gpu
        .rotary_sumcheck(&trace, &point, evaluate(&expected, &point))
        .unwrap();
    let bit = prepared.flipped_bit;
    let (result, terminal) = prove_prepared(prepared.kernel, prepared.claim);
    let mut flipped = result.challenges;
    flipped[bit] = F::one() - flipped[bit];
    assert_eq!(
        terminal[1],
        evaluate(
            &reference
                .iter()
                .map(|&x| F::from_i64(i64::from(x)))
                .collect::<Vec<_>>(),
            &flipped
        )
    );
}

#[test]
fn literal_qwen3_streams_two_gqa_layers_and_matches_independent_integer_execution() {
    use akita_gpu_prover::{
        Affine, AttentionTrace, MlpWeights, Normalization, Qwen3, Qwen3Layer, Qwen3LayerTrace,
        Qwen3Parameters, Qwen3Recorder,
    };
    fn weights(outputs: usize, inputs: usize, seed: usize) -> Vec<i32> {
        (0..outputs * inputs)
            .map(|i| ((i * 7 + seed * 11) % 13) as i32 - 6)
            .collect()
    }
    fn project(x: &[i32], rows: usize, inputs: usize, outputs: usize, seed: usize) -> Vec<i32> {
        let w = weights(outputs, inputs, seed);
        (0..rows * outputs)
            .map(|i| {
                ((0..inputs)
                    .map(|j| {
                        i64::from(x[(i / outputs) * inputs + j])
                            * i64::from(w[(i % outputs) * inputs + j])
                    })
                    .sum::<i64>()
                    >> 4) as i32
            })
            .collect()
    }
    fn norm(x: &[i32], width: usize) -> Vec<i32> {
        x.chunks(width)
            .flat_map(|row| {
                let variance = row
                    .iter()
                    .map(|&x| i64::from(x) * i64::from(x))
                    .sum::<i64>()
                    / width as i64
                    + 4;
                let mut root = 0;
                while (root + 1) * (root + 1) <= variance {
                    root += 1;
                }
                row.iter()
                    .map(move |&v| (i64::from(v) * 16).div_euclid(root) as i32)
            })
            .collect()
    }
    fn head(x: &[i32], h: usize, heads: usize) -> Vec<i32> {
        x.chunks(heads * 2)
            .flat_map(|r| r[h * 2..h * 2 + 2].iter().copied())
            .collect()
    }
    fn rotary(x: &[i32]) -> Vec<i32> {
        let c = [16, 8, 0, -8];
        let s = [0, 8, 16, 8];
        x.chunks(2)
            .enumerate()
            .flat_map(|(i, r)| {
                [
                    (r[0] * c[i] - r[1] * s[i]) >> 4,
                    (r[1] * c[i] + r[0] * s[i]) >> 4,
                ]
            })
            .collect()
    }
    let gpu = Gpu::new().unwrap();
    let affine = |outputs, inputs, seed| Affine {
        weights: gpu.integers(&weights(outputs, inputs, seed)).unwrap(),
        bias: gpu.integers(&vec![0; outputs]).unwrap(),
    };
    let normalization = |width| Normalization {
        gain: gpu.integers(&vec![16; width]).unwrap(),
        bias: gpu.integers(&vec![0; width]).unwrap(),
        epsilon: 4,
        centered: false,
    };
    let embedding: Vec<i32> = (0..16).map(|i| (i * 19 % 61) - 30).collect();
    let table = [16, 12, 8, 4, 2, 1, 0, 0];
    let layers = (0..2)
        .map(|layer| {
            let s = layer * 7;
            Qwen3Layer {
                input_norm: normalization(4),
                query: affine(8, 4, s),
                key: affine(4, 4, s + 1),
                value: affine(4, 4, s + 2),
                query_norm: normalization(2),
                key_norm: normalization(2),
                output: affine(4, 8, s + 3),
                post_norm: normalization(4),
                mlp: MlpWeights {
                    up: affine(6, 4, s + 4),
                    gate: Some(affine(6, 4, s + 5)),
                    down: affine(4, 6, s + 6),
                    table: gpu.integers(&[0; 8]).unwrap(),
                    lower: -4,
                },
            }
        })
        .collect();
    let mut model = Qwen3 {
        parameters: Qwen3Parameters {
            hidden: 4,
            query_heads: 4,
            kv_heads: 2,
            head_width: 2,
            query_rows: 2,
            bits: 4,
            score_shift: 5,
            score_factor: 1,
        },
        embedding: gpu.integers(&embedding).unwrap(),
        layers,
        final_norm: normalization(4),
        cosine: gpu.integers(&[16, 8, 0, -8]).unwrap(),
        sine: gpu.integers(&[0, 8, 16, 8]).unwrap(),
        softmax: gpu.softmax_tables(&table, &table, 16).unwrap(),
    };
    let tokens = [0, 2, 3, 1];
    let mut input: Vec<_> = tokens
        .iter()
        .flat_map(|&t| {
            embedding[t as usize * 4..t as usize * 4 + 4]
                .iter()
                .copied()
        })
        .collect();
    let mut expected = vec![];
    for layer in 0..2 {
        let s = layer * 7;
        let normalized = norm(&input, 4);
        let q = project(&normalized, 4, 4, 8, s);
        let k = project(&normalized, 4, 4, 4, s + 1);
        let v = project(&normalized, 4, 4, 4, s + 2);
        let mut joined = vec![0; 32];
        for h in 0..4 {
            let q = rotary(&norm(&head(&q, h, 4), 2));
            let k = rotary(&norm(&head(&k, h / 2, 2), 2));
            let v = head(&v, h / 2, 2);
            for row in 0..4 {
                let scores: Vec<i32> = (0..=row)
                    .map(|j| {
                        ((i64::from(q[row * 2]) * i64::from(k[j * 2])
                            + i64::from(q[row * 2 + 1]) * i64::from(k[j * 2 + 1]))
                            >> 5) as i32
                    })
                    .collect();
                let mut shift = *scores.iter().max().unwrap();
                while scores
                    .iter()
                    .map(|&s| table[(shift - s).min(7) as usize])
                    .sum::<i32>()
                    > 16
                {
                    shift += 1;
                }
                for d in 0..2 {
                    joined[row * 8 + h * 2 + d] = (scores
                        .iter()
                        .enumerate()
                        .map(|(j, &score)| {
                            i64::from(table[(shift - score).min(7) as usize])
                                * i64::from(v[j * 2 + d])
                        })
                        .sum::<i64>()
                        >> 4) as i32;
                }
            }
        }
        let out = project(&joined, 4, 8, 4, s + 3);
        let residual: Vec<_> = input.iter().zip(out).map(|(&a, b)| a + b).collect();
        let post = norm(&residual, 4);
        let up = project(&post, 4, 4, 6, s + 4);
        let gate = project(&post, 4, 4, 6, s + 5);
        let product: Vec<_> = up
            .iter()
            .zip(gate)
            .map(|(&a, b)| ((i64::from(a) * i64::from(b.max(0))) >> 4) as i32)
            .collect();
        let down = project(&product, 4, 6, 4, s + 6);
        let output: Vec<_> = residual.iter().zip(down).map(|(&a, b)| a + b).collect();
        expected.push((input, joined, output.clone()));
        input = output;
    }
    struct Recorder<'a> {
        gpu: &'a Gpu,
        expected: &'a [(Vec<i32>, Vec<i32>, Vec<i32>)],
        tiles: usize,
        layers: usize,
    }
    impl Qwen3Recorder for Recorder<'_> {
        fn attention(
            &mut self,
            layer: usize,
            head: usize,
            start: usize,
            trace: AttentionTrace,
        ) -> akita_gpu_prover::Result<()> {
            let values = self.gpu.public_values(&trace.output.output)?;
            let expected = &self.expected[layer].1;
            let want: Vec<_> = (start..start + 2)
                .flat_map(|r| {
                    (0..2).map(move |d| F::from_i64(i64::from(expected[r * 8 + head * 2 + d])))
                })
                .collect();
            assert_eq!(values, want);
            self.tiles += 1;
            Ok(())
        }
        fn layer(&mut self, layer: usize, trace: Qwen3LayerTrace) -> akita_gpu_prover::Result<()> {
            for (got, want) in [
                (&trace.input, &self.expected[layer].0),
                (&trace.joined, &self.expected[layer].1),
                (&trace.output.output, &self.expected[layer].2),
            ] {
                assert_eq!(
                    self.gpu.public_values(got)?,
                    want.iter()
                        .map(|&x| F::from_i64(i64::from(x)))
                        .collect::<Vec<_>>()
                );
            }
            self.layers += 1;
            Ok(())
        }
    }
    let mut recorder = Recorder {
        gpu: &gpu,
        expected: &expected,
        tiles: 0,
        layers: 0,
    };
    let result = gpu.qwen3(&model, &tokens, &mut recorder).unwrap();
    assert_eq!(
        gpu.public_values(&result.output).unwrap(),
        norm(&input, 4)
            .iter()
            .map(|&x| F::from_i64(i64::from(x)))
            .collect::<Vec<_>>()
    );
    assert_eq!((recorder.layers, recorder.tiles), (2, 16));
    model.parameters.query_heads = 3;
    assert!(gpu.qwen3(&model, &tokens, &mut recorder).is_err());
}

#[test]
fn compact_source_openings_match_native_lagrange_geometry_and_digit_order() {
    use akita_gpu_prover::OpeningParameters;
    use akita_params::{ring_opening_point_from_field, BasisMode};
    let gpu = Gpu::new().unwrap();
    let (degree, positions, blocks) = (16usize, 8usize, 4usize);
    let p = OpeningParameters {
        degree,
        positions,
        bits: 8,
        depth: 17,
    };
    let n = degree * positions * blocks;
    let point: Vec<_> = (0..n.ilog2()).map(|i| value(i as usize + 4903)).collect();
    let alpha = degree.ilog2() as usize;
    let split = alpha + positions.ilog2() as usize;
    let native =
        ring_opening_point_from_field(&point[alpha..], positions, blocks, BasisMode::Lagrange)
            .unwrap();
    for onehot in [false, true] {
        let values: Vec<_> = (0..n)
            .map(|i| {
                if onehot {
                    F::from_u64(u64::from((i / 16 * 7 % 17) == i % 16))
                } else {
                    F::from_i64((i * 13 % 255) as i64 - 127)
                }
            })
            .collect();
        let source = if onehot {
            gpu.one_hot(&(0..n / 16).map(|r| (r * 7 % 17) as u8).collect::<Vec<_>>())
                .unwrap()
        } else {
            gpu.digits(
                &(0..n)
                    .map(|i| ((i * 13 % 255) as i16 - 127) as i8)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let prepared = gpu.prepare_opening(&source, &point, p, p.degree).unwrap();
        let want: Vec<_> = (0..blocks * degree)
            .map(|i| {
                (0..positions)
                    .map(|position| {
                        values[(i / degree * positions + position) * degree + i % degree]
                            * native.position_weights[position]
                    })
                    .sum::<F>()
            })
            .collect();
        assert_eq!(gpu.public_values(&prepared.rows).unwrap(), want);
        let folded: Vec<_> = (0..degree)
            .map(|c| {
                (0..blocks)
                    .map(|b| want[b * degree + c] * native.live_block_weights[b])
                    .sum::<F>()
            })
            .collect();
        assert_eq!(gpu.public_values(&prepared.folded).unwrap(), folded);
        assert_eq!(prepared.evaluation, evaluate(&values, &point));
        assert_eq!(prepared.evaluation, evaluate(&folded, &point[..alpha]));
        assert_eq!(point.len() - split, blocks.ilog2() as usize);
        let digits = gpu.public_values(&prepared.digits).unwrap();
        for (i, &v) in want.iter().enumerate() {
            let mut recovered = F::zero();
            let mut power = F::one();
            for d in 0..p.depth {
                recovered += digits[(i / degree * p.depth + d) * degree + i % degree] * power;
                power *= F::from_u64(256);
            }
            assert_eq!(recovered, v);
        }
        assert!(gpu
            .prepare_opening(&source, &point[..point.len() - 1], p, p.degree)
            .is_err());
    }
}

#[test]
fn native_sparse_ring_challenges_fold_compact_sources_with_exact_norm_admission() {
    use akita_challenges::SparseChallenge;
    use akita_gpu_prover::{OpeningParameters, ResponseParameters};
    let gpu = Gpu::new().unwrap();
    let (degree, positions, blocks) = (16usize, 8usize, 4usize);
    let challenges: Vec<_> = (0..blocks)
        .map(|b| SparseChallenge {
            positions: vec![0, (b + 1) as u32, 15].into(),
            coeffs: vec![1, -2, 3].into(),
        })
        .collect();
    for onehot in [false, true] {
        let n = degree * positions * blocks;
        let values: Vec<i64> = (0..n)
            .map(|i| {
                if onehot {
                    i64::from((i / 16 * 7 % 17) == i % 16)
                } else {
                    (i * 11 % 256) as i64 - 128
                }
            })
            .collect();
        let source = if onehot {
            gpu.one_hot(&(0..n / 16).map(|r| (r * 7 % 17) as u8).collect::<Vec<_>>())
                .unwrap()
        } else {
            gpu.digits(&values.iter().map(|&x| x as i8).collect::<Vec<_>>())
                .unwrap()
        };
        let mut want = vec![0i64; positions * degree];
        for (b, challenge) in challenges.iter().enumerate() {
            for position in 0..positions {
                for c in 0..degree {
                    for (&shift, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs)
                    {
                        let index = c + shift as usize;
                        want[position * degree + index % degree] += values
                            [(b * positions + position) * degree + c]
                            * i64::from(coefficient)
                            * if index >= degree { -1 } else { 1 };
                    }
                }
            }
        }
        let norm = want.iter().map(|&v| (v as i128 * v as i128) as u128).sum();
        let p = ResponseParameters {
            opening: OpeningParameters {
                degree,
                positions,
                bits: 8,
                depth: 2,
            },
            coefficient_cap: 4096,
            norm_cap: norm,
        };
        let response = gpu.fold_response(&source, &challenges, p).unwrap();
        assert_eq!(response.norm, norm);
        assert_eq!(
            gpu.public_values(&response.values).unwrap(),
            want.iter().map(|&x| F::from_i64(x)).collect::<Vec<_>>()
        );
        assert!(gpu
            .fold_response(
                &source,
                &challenges,
                ResponseParameters {
                    norm_cap: norm - 1,
                    ..p
                }
            )
            .is_err());
        assert!(gpu
            .fold_response(
                &source,
                &challenges,
                ResponseParameters {
                    coefficient_cap: 0,
                    ..p
                }
            )
            .is_err());
        let mut bad = challenges.clone();
        bad[0].positions[1] = 0;
        assert!(gpu.fold_response(&source, &bad, p).is_err());
    }
}

#[test]
fn native_digit_range_tree_uses_compact_nodes_and_replays_every_sumcheck_stage() {
    use akita_params::DigitRangePlan;
    let gpu = Gpu::new().unwrap();
    for basis in [4, 8, 16, 32, 64] {
        let plan = DigitRangePlan::new(basis).unwrap();
        let digits: Vec<_> = (0..512)
            .map(|i| (i % basis) as i8 - (basis / 2) as i8)
            .collect();
        let source = gpu.digits(&digits).unwrap();
        let mut tau: Vec<_> = (0..9).map(|i| value(i + 5101)).collect();
        let mut weights = vec![F::one()];
        let mut claim = F::zero();
        for stage in 0..plan.stage_count() {
            let kernel = gpu
                .digit_range_stage(&source, plan, stage, &tau, &weights)
                .unwrap();
            let shape = akita_sumcheck::SumcheckShape::new(9, kernel.degree()).unwrap();
            let mut kernel = NativeEq { kernel, claim };
            let mut prover = NativeProver(akita_transcript::new_prover_channel(
                b"gpu-native-range-tree",
            ));
            let (point, output) = akita_sumcheck::prove_eq_factored_sumcheck::<F, F, _, _>(
                &mut kernel,
                &mut prover,
                shape,
                stage as u32,
            )
            .unwrap();
            let child = kernel.kernel.terminal_values().unwrap();
            let expected = if stage < plan.product_stage_arities().len() {
                child
                    .chunks(plan.product_stage_arities()[stage])
                    .zip(&weights)
                    .map(|(children, &weight)| weight * children.iter().copied().product::<F>())
                    .sum::<F>()
            } else {
                let coefficients = plan
                    .batch_leaf_polynomials(&weights, &plan.leaf_coeffs::<F>())
                    .unwrap();
                let dense: Vec<_> = digits
                    .iter()
                    .map(|&d| {
                        let d = i64::from(d);
                        F::from_i64(d * (d + 1))
                    })
                    .collect();
                assert_eq!(child[0], evaluate(&dense, &point));
                plan.evaluate_leaf_polynomial(&coefficients, child[0])
            };
            assert_eq!(output, expected);
            let bytes = prover.0.narg_string();
            let mut verifier = NativeVerifier(akita_transcript::new_verifier_channel(
                b"gpu-native-range-tree",
                bytes,
            ));
            assert_eq!(
                akita_sumcheck::verify_eq_factored_sumcheck::<F, F, _, _>(
                    &tau,
                    claim,
                    shape,
                    &mut verifier,
                    stage as u32,
                    |_| Ok(expected)
                )
                .unwrap(),
                point
            );
            verifier.0.check_eof().unwrap();
            weights = plan.interstage_batch_weights(value(stage + 5203), child.len());
            claim = plan.batch_claims(&weights, &child).unwrap();
            tau = point;
        }
        let mut bad = digits;
        bad[0] = (basis / 2) as i8;
        let mut kernel = gpu
            .digit_range_stage(&gpu.digits(&bad).unwrap(), plan, 0, &tau, &[F::one()])
            .unwrap();
        assert!(kernel.round_polynomial(0, F::zero()).is_err());
    }
}

#[test]
fn quotient_lift_preserves_the_ordinary_polynomial_identity_without_host_witnesses() {
    let gpu = Gpu::new().unwrap();
    let (degree, rows, columns, blocks) = (16usize, 3usize, 5usize, 2usize);
    let matrix: Vec<_> = (0..rows * columns * degree)
        .map(|i| value(i + 5407))
        .collect();
    let key = gpu.relation_key(&matrix, rows, columns, degree).unwrap();
    for onehot in [false, true] {
        let n = blocks * columns * degree;
        let values: Vec<_> = (0..n)
            .map(|i| {
                if onehot {
                    i64::from((i / 16 * 11 % 17) == i % 16)
                } else {
                    (i * 7 % 255) as i64 - 127
                }
            })
            .collect();
        let source = if onehot {
            gpu.one_hot(&(0..n / 16).map(|r| (r * 11 % 17) as u8).collect::<Vec<_>>())
                .unwrap()
        } else {
            gpu.digits(&values.iter().map(|&x| x as i8).collect::<Vec<_>>())
                .unwrap()
        };
        gpu.reset_metrics();
        let product = gpu.relation_product(&key, &source).unwrap();
        assert_eq!(
            (
                gpu.metrics().submissions,
                gpu.metrics().dispatches,
                gpu.metrics().host_inspected_bytes
            ),
            (1, 9, 0)
        );
        let reduced = gpu.public_values(&product.reduced).unwrap();
        let quotient = gpu.public_values(&product.quotient).unwrap();
        let z = value(5501);
        let polynomial = |coefficients: &[F]| {
            coefficients
                .iter()
                .rev()
                .fold(F::zero(), |acc, &c| acc * z + c)
        };
        for block in 0..blocks {
            for row in 0..rows {
                let mut full = vec![F::zero(); 2 * degree];
                let mut lhs = F::zero();
                for col in 0..columns {
                    let a =
                        &matrix[(row * columns + col) * degree..(row * columns + col + 1) * degree];
                    let x: Vec<_> = values
                        [(block * columns + col) * degree..(block * columns + col + 1) * degree]
                        .iter()
                        .map(|&x| F::from_i64(x))
                        .collect();
                    lhs += polynomial(a) * polynomial(&x);
                    for i in 0..degree {
                        for j in 0..degree {
                            full[i + j] += a[i] * x[j];
                        }
                    }
                }
                let at = (block * rows + row) * degree;
                for j in 0..degree {
                    assert_eq!(quotient[at + j], full[degree + j]);
                    assert_eq!(reduced[at + j], full[j] - full[degree + j]);
                }
                assert_eq!(
                    lhs,
                    polynomial(&reduced[at..at + degree])
                        + ((0..degree).fold(F::one(), |p, _| p * z) + F::one())
                            * polynomial(&quotient[at..at + degree])
                );
            }
        }
    }
}

#[test]
fn native_recursive_layout_rejects_missing_segments_before_gpu_assembly() {
    use akita_params::{
        RelationRowGeometry, WitnessLayout, WitnessQuotientRowLayout, WitnessUnitLayout,
    };
    let gpu = Gpu::new().unwrap();
    let row = RelationRowGeometry::native(4).unwrap();
    let layout = WitnessLayout::new_for_test(
        vec![WitnessUnitLayout::new_for_test(
            0,
            0,
            0,
            2,
            0..12,
            12..20,
            row,
            20..32,
        )],
        vec![WitnessQuotientRowLayout::new_for_test(row, 32..40)],
        2,
    );
    let values: Vec<i8> = (0..64).map(|i| i as i8 - 32).collect();
    let source = gpu.digits(&values).unwrap();
    let mut parts = [
        DigitPart {
            source: &source,
            range: 8..20,
            destination: 0,
        },
        DigitPart {
            source: &source,
            range: 4..12,
            destination: 12,
        },
        DigitPart {
            source: &source,
            range: 28..40,
            destination: 20,
        },
        DigitPart {
            source: &source,
            range: 48..56,
            destination: 32,
        },
    ];
    let witness = gpu.assemble_witness(&layout, 64, &parts).unwrap();
    assert_eq!(witness.allocated_bytes(), 64);
    let mut expected: Vec<_> = parts
        .iter()
        .flat_map(|p| {
            values[p.range.clone()]
                .iter()
                .map(|&x| F::from_i64(i64::from(x)))
        })
        .collect();
    expected.resize(64, F::zero());
    assert_eq!(gpu.public_values(&witness).unwrap(), expected);
    let split: Vec<_> = parts
        .iter()
        .flat_map(|part| {
            let mid = part.range.start + part.range.len() / 2;
            [
                DigitPart {
                    source: part.source,
                    range: part.range.start..mid,
                    destination: part.destination,
                },
                DigitPart {
                    source: part.source,
                    range: mid..part.range.end,
                    destination: part.destination + mid - part.range.start,
                },
            ]
        })
        .collect();
    let subdivided = gpu.assemble_witness(&layout, 64, &split).unwrap();
    assert_eq!(gpu.public_values(&subdivided).unwrap(), expected);
    assert!(gpu.assemble_witness(&layout, 64, &parts[..3]).is_err());
    assert!(gpu.assemble_witness(&layout, 32, &parts).is_err());
    parts[0].destination = 1;
    assert!(gpu.assemble_witness(&layout, 64, &parts).is_err());
}

#[test]
fn zero_extended_fields_fold_only_their_live_prefix_including_an_odd_length() {
    let gpu = Gpu::new().unwrap();
    let values: Vec<_> = (0..37).map(|i| value(i + 5609)).collect();
    let prefix = gpu.fields(&values).unwrap();
    let extended = gpu.zero_extend(&prefix, 1024).unwrap();
    assert_eq!(extended.allocated_bytes(), 37 * 16);
    let point: Vec<_> = (0..10).map(|i| value(i + 5701)).collect();
    let mut dense = values;
    dense.resize(1024, F::zero());
    let eq: Vec<_> = (0..1024).map(|i| eq_at(&point, i)).collect();
    check(
        &gpu,
        vec![extended, gpu.equality(&point).unwrap()],
        &[dense, eq],
        &[Term::new(F::one(), &[0, 0, 1]).unwrap()],
        false,
    );
}

#[test]
fn physical_response_norm_and_native_range_leaf_share_one_gpu_sumcheck() {
    use akita_challenges::SparseChallenge;
    use akita_gpu_prover::{OpeningParameters, ResponseParameters};
    let gpu = Gpu::new().unwrap();
    let addresses: Vec<_> = (0..32).map(|i| ((i * 11 + 7) % 17) as u8).collect();
    let source = gpu.one_hot(&addresses).unwrap();
    let challenges: Vec<_> = (0..4)
        .map(|b| SparseChallenge {
            positions: vec![0, b + 1].into(),
            coeffs: vec![1, -2].into(),
        })
        .collect();
    let response = gpu
        .fold_response(
            &source,
            &challenges,
            ResponseParameters {
                opening: OpeningParameters {
                    degree: 16,
                    positions: 8,
                    bits: 3,
                    depth: 4,
                },
                coefficient_cap: 12,
                norm_cap: 1 << 20,
            },
        )
        .unwrap();
    let virtual_response = gpu
        .zero_extend(&response.values, response.digits.len())
        .unwrap();
    assert_eq!(virtual_response.allocated_bytes(), 128 * 16);
    let tau: Vec<_> = (0..9).map(|i| value(i + 5801)).collect();
    let plan = akita_params::DigitRangePlan::new(8).unwrap();
    let gamma = value(5903);
    let claim = gamma * F::from_u128(response.norm);
    let (reduction, values) = prove_prepared(
        gpu.digit_range_norm(
            &response.digits,
            &virtual_response,
            plan,
            &tau,
            &[F::one()],
            gamma,
        )
        .unwrap(),
        claim,
    );
    let equality = tau
        .iter()
        .zip(&reduction.challenges)
        .map(|(&a, &b)| (F::one() - a) * (F::one() - b) + a * b)
        .product::<F>();
    let polynomial = plan.leaf_coeffs::<F>();
    assert_eq!(
        reduction.output_claim,
        equality * plan.evaluate_leaf_polynomial(&polynomial[0], values[0])
            + gamma * values[2] * values[2]
    );
    let mut wrong = gpu
        .digit_range_norm(
            &response.digits,
            &virtual_response,
            plan,
            &tau,
            &[F::one()],
            gamma,
        )
        .unwrap();
    assert!(wrong.prove_round(None, 0, claim + gamma).is_err());
}

#[test]
fn physical_response_evaluations_reduce_to_canonical_z_digits_on_gpu() {
    use akita_gpu_prover::OpeningParameters;
    use akita_params::{RelationRowGeometry, WitnessLayout, WitnessUnitLayout};
    let gpu = Gpu::new().unwrap();
    let row = RelationRowGeometry::native(4).unwrap();
    let layout = WitnessLayout::new_for_test(
        vec![
            WitnessUnitLayout::new_for_test(0, 0, 0, 1, 0..24, 24..28, row, 28..32),
            WitnessUnitLayout::new_for_test(0, 1, 1, 1, 32..56, 56..60, row, 60..64),
        ],
        vec![],
        1,
    );
    let p = OpeningParameters {
        degree: 4,
        positions: 2,
        bits: 3,
        depth: 3,
    };
    let mut digits = vec![0i8; 512];
    for z in [0..24, 32..56] {
        for i in z {
            digits[i] = (i * 11 % 8) as i8 - 4;
        }
    }
    let source = gpu.digits(&digits).unwrap();
    let point: Vec<_> = (0..9).map(|i| value(i + 6007)).collect();
    let weights = gpu.response_weights(&layout, p, &point).unwrap();
    assert!(weights.allocated_bytes() < 512 * 16);
    let mut response = vec![0i64; 512];
    let mut public = vec![F::zero(); 512];
    for (unit, start) in [0usize, 32].into_iter().enumerate() {
        for r in 0..2 {
            for c in 0..4 {
                for d in 0..3 {
                    let at = start + (r * 3 + d) * 4 + c;
                    let physical = unit * 8 + r * 4 + c;
                    response[physical] += i64::from(digits[at]) * (1i64 << (3 * d));
                    public[at] = eq_at(&point, physical) * F::from_u64(1u64 << (3 * d));
                }
            }
        }
    }
    assert_eq!(gpu.public_values(&weights).unwrap(), public);
    let claim = evaluate(
        &response.iter().map(|&x| F::from_i64(x)).collect::<Vec<_>>(),
        &point,
    );
    let (reduction, values) = prove_prepared(
        Sumcheck::new(
            &gpu,
            vec![source, weights],
            vec![Term::new(F::one(), &[0, 1]).unwrap()],
        )
        .unwrap(),
        claim,
    );
    assert_eq!(values[1], evaluate(&public, &reduction.challenges));
    assert_eq!(reduction.output_claim, values[0] * values[1]);
}

#[test]
fn packed_opening_uses_native_axes_including_short_blocks_and_opening_role_projection() {
    use akita_gpu_prover::OpeningParameters;
    use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
    use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
    let gpu = Gpu::new().unwrap();
    for (degree, subring, opening_degree, positions, live) in [
        (256usize, 64usize, 64usize, 8usize, 32usize),
        (128, 64, 64, 8, 4),
        (128, 128, 64, 8, 16),
        (128, 64, 64, 8, 13),
        (128, 64, 64, 8, 33),
    ] {
        let n = degree * live;
        let point: Vec<_> = (0..n.next_power_of_two().ilog2())
            .map(|i| value(i as usize + 6203))
            .collect();
        let geometry = SubringCoefficientPackingGeometry::try_new(1, degree, subring).unwrap();
        let tables = SubringCoefficientPackingTables::new(
            PreparedSubringCoefficientPackingPoint::new(
                geometry,
                BasisMode::Lagrange,
                live,
                positions,
                n.next_power_of_two().ilog2() as usize,
                &point,
            )
            .unwrap(),
        )
        .unwrap();
        let p = OpeningParameters {
            degree,
            positions,
            bits: 4,
            depth: 33,
        };
        let stride = degree / subring;
        for onehot in [false, true] {
            if onehot && !n.is_power_of_two() {
                continue;
            }
            let values: Vec<_> = (0..n)
                .map(|i| {
                    if onehot {
                        i64::from((i / 16 * 11 % 17) == i % 16)
                    } else {
                        (i * 7 % 255) as i64 - 127
                    }
                })
                .collect();
            let source = if onehot {
                gpu.one_hot(&(0..n / 16).map(|r| (r * 11 % 17) as u8).collect::<Vec<_>>())
                    .unwrap()
            } else {
                gpu.digits(&values.iter().map(|&x| x as i8).collect::<Vec<_>>())
                    .unwrap()
            };
            let trace = gpu
                .prepare_packed_opening(&source, &point, p, subring, opening_degree)
                .unwrap();
            let blocks = live.div_ceil(positions);
            let mut want = vec![F::zero(); blocks * subring];
            for (i, &value) in values.iter().enumerate() {
                let position = i / degree;
                let coefficient = i % degree;
                want[(position / positions) * subring + coefficient / stride] += F::from_i64(value)
                    * tables.packing_weights()[coefficient % stride]
                    * tables.position_weights()[position % positions];
            }
            assert_eq!(gpu.public_values(&trace.rows).unwrap(), want);
            assert_eq!(
                trace.evaluation,
                evaluate(
                    &values.iter().map(|&x| F::from_i64(x)).collect::<Vec<_>>(),
                    &point
                )
            );
            let digits = gpu.public_values(&trace.digits).unwrap();
            for (i, &value) in want.iter().enumerate() {
                let mut reconstructed = F::zero();
                let mut radix = F::one();
                for d in 0..p.depth {
                    reconstructed += digits
                        [(i / opening_degree * p.depth + d) * opening_degree + i % opening_degree]
                        * radix;
                    radix *= F::from_u64(16);
                }
                assert_eq!(reconstructed, value);
            }
        }
    }
}

#[test]
fn historical_k16_w8r2_schedule_is_admitted_from_the_pinned_native_catalog() {
    use akita_gpu_prover::AkitaPlan;
    for variables in [16usize, 20] {
        let plan = AkitaPlan::standard(variables, 1).unwrap();
        let root = &plan.schedule().root.params;
        assert_eq!(root.witness_chunk.num_chunks, 8);
        assert_eq!(root.witness_chunk.num_activated_levels, 2);
        assert!(matches!(
            root.opening_method(),
            akita_params::OpeningMethod::SubringCoefficientPacking { .. }
        ));
        assert_eq!(plan.descriptor().max_num_vars, variables);
        assert_eq!(plan.descriptor().max_num_batched_polys, 1);
        assert_eq!(
            plan.descriptor().num_field_elements,
            akita_params::setup_matrix_capacity_for_schedule(plan.schedule())
                .unwrap()
                .num_field_elements
        );
        assert_eq!(
            akita_config::unit_onehot_source_chunk_size::<akita_gpu_prover::AkitaConfig>().unwrap(),
            16
        );
    }
    assert!(AkitaPlan::standard(51, 1).is_err());
}

#[test]
fn sliced_b_commitment_preserves_native_polynomial_padding_for_unequal_slices() {
    use akita_params::{CommitmentSliceCount, CommitmentSliceGeometry};
    let gpu = Gpu::new().unwrap();
    let (inner_degree, degree, rank, depth, blocks, polys) =
        (16usize, 4usize, 2usize, 3usize, 5usize, 2usize);
    let geometry = CommitmentSliceGeometry::try_new(
        CommitmentSliceCount::TWO,
        blocks,
        polys,
        rank,
        depth,
        inner_degree,
        degree,
    )
    .unwrap();
    assert_ne!(
        geometry.block_ranges()[0].len(),
        geometry.block_ranges()[1].len()
    );
    let block_bytes = geometry.ring_elements_per_block_per_polynomial() * degree;
    let values: Vec<i8> = (0..geometry.logical_input_width() * degree)
        .map(|i| (i * 7 % 17) as i8 - 8)
        .collect();
    let source = gpu.digits(&values).unwrap();
    let rows = 3;
    let cols = geometry.physical_input_width();
    let matrix: Vec<_> = (0..rows * cols * degree).map(|i| value(i + 6401)).collect();
    let key = gpu.ring_key(&matrix, rows, cols, degree).unwrap();
    gpu.reset_metrics();
    let commitment = gpu.sliced_outer_commit(&key, &source, &geometry).unwrap();
    assert_eq!(
        (
            gpu.metrics().submissions,
            gpu.metrics().dispatches,
            gpu.metrics().host_inspected_bytes
        ),
        (1, 5, 0)
    );
    let mut expected = vec![];
    for range in geometry.block_ranges() {
        for poly in 0..polys {
            expected.extend_from_slice(
                &values[(poly * blocks + range.start) * block_bytes
                    ..(poly * blocks + range.end) * block_bytes],
            );
            expected.resize(
                expected.len() + (geometry.max_blocks_per_slice() - range.len()) * block_bytes,
                0,
            );
        }
    }
    assert_eq!(
        gpu.public_values(&commitment.input).unwrap(),
        expected
            .iter()
            .map(|&x| F::from_i64(i64::from(x)))
            .collect::<Vec<_>>()
    );
    let mut root = vec![F::zero(); geometry.slice_count().get() * rows * degree];
    for slice in 0..geometry.slice_count().get() {
        for row in 0..rows {
            for col in 0..cols {
                for i in 0..degree {
                    for j in 0..degree {
                        let term = matrix[(row * cols + col) * degree + i]
                            * F::from_i64(i64::from(expected[(slice * cols + col) * degree + j]));
                        let at = (slice * rows + row) * degree + (i + j) % degree;
                        root[at] += if i + j >= degree { -term } else { term };
                    }
                }
            }
        }
    }
    assert_eq!(gpu.public_values(&commitment.root).unwrap(), root);
    assert!(gpu
        .sliced_outer_commit(
            &key,
            &gpu.digits(&values[..values.len() - 4]).unwrap(),
            &geometry
        )
        .is_err());
}

#[test]
fn native_negative_binary_compression_stays_bit_packed_through_the_gpu_ring_product() {
    use akita_params::{CompressionMapPlan, PackedNegativeBinary, SisModulusProfileId};
    let gpu = Gpu::new().unwrap();
    let values: Vec<_> = (0..16)
        .map(|i| {
            if i == 0 {
                F::zero()
            } else if i == 1 {
                -F::one()
            } else {
                value(i + 6607)
            }
        })
        .collect();
    let map =
        CompressionMapPlan::new(SisModulusProfileId::Q128OffsetA7F7, values.len(), 32, 1).unwrap();
    let native = PackedNegativeBinary::from_coefficients(map, &values).unwrap();
    let expanded: Vec<i8> = native
        .expand_rows::<32>()
        .unwrap()
        .into_iter()
        .flatten()
        .collect();
    let matrix: Vec<_> = (0..map.input_width() * 32)
        .map(|i| value(i + 6703))
        .collect();
    let key = gpu.ring_key(&matrix, 1, map.input_width(), 32).unwrap();
    let source = gpu.fields(&values).unwrap();
    gpu.reset_metrics();
    let compressed = gpu.compress_map(&source, &key, map).unwrap();
    assert_eq!(
        (
            gpu.metrics().submissions,
            gpu.metrics().dispatches,
            gpu.metrics().host_inspected_bytes
        ),
        (1, 5, 0)
    );
    assert_eq!(
        compressed.digits.allocated_bytes(),
        map.packed_digit_bytes()
    );
    assert_eq!(
        gpu.public_values(&compressed.digits).unwrap(),
        expanded
            .iter()
            .map(|&d| F::from_i64(i64::from(d)))
            .collect::<Vec<_>>()
    );
    let reference = gpu
        .inner_commit(&key, &gpu.digits(&expanded).unwrap())
        .unwrap();
    assert_eq!(
        gpu.public_values(&compressed.image).unwrap(),
        gpu.public_values(&reference).unwrap()
    );
    let assembled = gpu
        .assemble_digits(
            expanded.len() + 8,
            &[DigitPart {
                source: &compressed.digits,
                range: 3..expanded.len() - 3,
                destination: 5,
            }],
        )
        .unwrap();
    let mut want = vec![F::zero(); expanded.len() + 8];
    for (j, &digit) in expanded[3..expanded.len() - 3].iter().enumerate() {
        want[5 + j] = F::from_i64(i64::from(digit));
    }
    assert_eq!(gpu.public_values(&assembled).unwrap(), want);
}

#[test]
fn the_native_compression_ladder_keeps_its_bits_and_quotients_on_gpu() {
    use akita_gpu_prover::AkitaPlan;
    use akita_params::{CompressionChainPlan, PackedNegativeBinary, SisModulusProfileId};
    let gpu = Gpu::new().unwrap();
    let public = AkitaPlan::standard(16, 1).unwrap();
    let values: Vec<_> = (0..64).map(|i| value(i + 6803)).collect();
    let plan = CompressionChainPlan::for_complete_source(
        SisModulusProfileId::Q128OffsetA7F7,
        values.len(),
    )
    .unwrap();
    let keys = gpu
        .compression_keys(
            &plan,
            public.descriptor(),
            akita_params::RingRelationMode::QuotientLift,
        )
        .unwrap();
    let source = gpu.fields(&values).unwrap();
    gpu.reset_metrics();
    let trace = gpu.compression_chain(&source, &plan, &keys).unwrap();
    assert_eq!(gpu.metrics().host_inspected_bytes, 0);
    assert_eq!(trace.stages.len(), plan.maps().len());
    assert_eq!(trace.terminal.len(), plan.terminal_coefficients());
    let mut reference = values;
    for (map, stage) in plan.maps().iter().zip(&trace.stages) {
        let native = PackedNegativeBinary::from_coefficients(*map, &reference).unwrap();
        let digits: Vec<i8> = native
            .bytes()
            .iter()
            .flat_map(|&word| (0..8).map(move |j| if (word >> j) & 1 != 0 { -1 } else { 0 }))
            .take(map.padded_digit_count())
            .collect();
        assert_eq!(stage.digits.allocated_bytes(), native.bytes().len());
        assert_eq!(
            gpu.public_values(&stage.digits).unwrap(),
            digits
                .iter()
                .map(|&d| F::from_i64(i64::from(d)))
                .collect::<Vec<_>>()
        );
        let matrix = akita_types::derive_public_matrix_prefix::<F>(
            map.input_width() * map.ring_dimension(),
            &public.descriptor().setup_seed,
        );
        let d = map.ring_dimension();
        let mut full = vec![F::zero(); 2 * d];
        for c in 0..map.input_width() {
            for i in 0..d {
                for j in 0..d {
                    full[i + j] += matrix.as_field_slice()[c * d + i]
                        * F::from_i64(i64::from(digits[c * d + j]));
                }
            }
        }
        assert_eq!(
            gpu.public_values(stage.quotient.as_ref().unwrap()).unwrap(),
            full[d..].to_vec()
        );
        reference = (0..d).map(|j| full[j] - full[d + j]).collect();
    }
    assert_eq!(gpu.public_values(&trace.terminal).unwrap(), reference);
}

#[test]
fn native_stage1_stream_replays_grinding_and_rejects_modified_messages() {
    use akita_params::{
        ChallengeFieldOrder, DigitRangePlan, GrindingPlan, GrindingRun, GrindingSite,
        SumcheckProtocol,
    };
    use akita_types::{GrindingReplay, GrindingSumcheckVerifier, ProverGrinding, VerifierGrinding};
    let gpu = Gpu::new().unwrap();
    let rounds = 9;
    let order =
        ChallengeFieldOrder::from_field(128, 1, (-F::one()).to_canonical_u128() + 1).unwrap();
    for basis in [4, 8, 16, 32, 64] {
        let range = DigitRangePlan::new(basis).unwrap();
        // This is only a Stage-1 fragment. Full PCS uses its admitted schedule's plan.
        let mut runs = Vec::new();
        for (stage, shape) in range.stage_shapes(rounds).iter().enumerate() {
            for round in 0..rounds {
                runs.push(
                    GrindingRun::proof_of_work(
                        GrindingSite::SumcheckRound {
                            protocol: SumcheckProtocol::Stage1,
                            level: 0,
                            stage: stage as u32,
                            round: round as u32,
                        },
                        (shape.sumcheck_proof.1 + 1) as u64,
                        order,
                    )
                    .unwrap(),
                );
            }
            if shape.child_claims > 0 {
                runs.push(
                    GrindingRun::proof_of_work(
                        GrindingSite::Stage1InterstageBatch {
                            level: 0,
                            stage: stage as u32,
                        },
                        shape.child_claims as u64,
                        order,
                    )
                    .unwrap(),
                );
            }
        }
        let plan = GrindingPlan::new(runs, order).unwrap();
        let digits: Vec<_> = (0..1 << rounds)
            .map(|i| (i % basis) as i8 - (basis / 2) as i8)
            .collect();
        let images: Vec<_> = digits
            .iter()
            .map(|&d| {
                let d = i64::from(d);
                F::from_i64(d * (d + 1))
            })
            .collect();
        let tau: Vec<_> = (0..rounds).map(|i| value(i + 7001)).collect();
        let mut prover = akita_transcript::new_prover_channel(b"metal-native-stage1");
        let mut grinding = ProverGrinding::new(&mut prover, &plan);
        let reduction = gpu
            .prove_stage1(
                &gpu.digits(&digits).unwrap(),
                range,
                &tau,
                None,
                &mut grinding,
                0,
            )
            .unwrap();
        grinding.finish().unwrap();
        let proof = prover.narg_string().to_vec();
        let replay = |bytes: &[u8]| -> Result<(), akita_error::AkitaError> {
            let mut verifier =
                akita_transcript::new_verifier_channel(b"metal-native-stage1", bytes);
            let mut grinding = VerifierGrinding::new(&mut verifier, &plan);
            let mut equality = tau.clone();
            let mut weights = vec![F::one()];
            let mut claim = F::zero();
            for (stage, shape) in range.stage_shapes(rounds).iter().enumerate() {
                let mut channel = GrindingSumcheckVerifier::<F, F>::new(
                    &mut grinding,
                    SumcheckProtocol::Stage1,
                    0,
                    stage as u32,
                );
                let result = akita_sumcheck::verify_eq_factored_sumcheck_rounds::<F, F, _>(
                    &equality,
                    claim,
                    akita_sumcheck::SumcheckShape::new(rounds, shape.sumcheck_proof.1)?,
                    &mut channel,
                    0,
                )?;
                if shape.child_claims > 0 {
                    let mut children = vec![F::zero(); shape.child_claims];
                    akita_types::stage1_child_claims::<F, F, _>(
                        &mut grinding,
                        0,
                        stage as u32,
                        &mut children,
                    )?;
                    let expected = children
                        .chunks(range.product_stage_arities()[stage])
                        .zip(&weights)
                        .map(|(c, &w)| w * c.iter().copied().product::<F>())
                        .sum::<F>();
                    if result.output_claim != expected {
                        return Err(akita_error::AkitaError::InvalidProof);
                    }
                    let gamma = grinding.grinded_ext_challenge::<F>(
                        GrindingSite::Stage1InterstageBatch {
                            level: 0,
                            stage: stage as u32,
                        },
                    )?;
                    weights = range.interstage_batch_weights(gamma, children.len());
                    claim = range.batch_claims(&weights, &children)?;
                } else {
                    let image = akita_types::stage1_range_image::<F, F, _>(
                        &mut grinding,
                        0,
                        stage as u32,
                        F::zero(),
                    )?;
                    let coefficients =
                        range.batch_leaf_polynomials(&weights, &range.leaf_coeffs::<F>())?;
                    if result.output_claim != range.evaluate_leaf_polynomial(&coefficients, image)
                        || image != evaluate(&images, &result.challenges)
                        || image != reduction.range_image
                        || result.challenges != reduction.point
                    {
                        return Err(akita_error::AkitaError::InvalidProof);
                    }
                }
                equality = result.challenges;
            }
            grinding.finish()?.check_eof(verifier)?;
            Ok(())
        };
        replay(&proof).unwrap();
        let mut modified = proof.clone();
        modified[0] ^= 1;
        assert!(replay(&modified).is_err());
        assert!(replay(&proof[..proof.len() - 1]).is_err());
        let mut trailing = proof;
        trailing.push(0);
        assert!(replay(&trailing).is_err());
    }
}

#[test]
fn admitted_schedule_drives_each_recursive_witness_layout() {
    use akita_gpu_prover::AkitaPlan;
    for variables in [16, 20] {
        let public = AkitaPlan::standard(variables, 1).unwrap();
        for level in 0..public.schedule().num_fold_levels() - 1 {
            let plan = public.relation_plan(level).unwrap();
            plan.witness_layout().validate_internal_ranges().unwrap();
            println!(
                "nv={variables} level={level} live={} domain={} compression={}",
                plan.digit_witness_domain().live_len(),
                plan.digit_witness_domain().domain_len(),
                plan.witness_layout().compression_layers().len()
            );
            let fold = if level == 0 {
                &public.schedule().root
            } else {
                &public.schedule().recursive_folds[level - 1]
            };
            assert_eq!(
                plan.digit_witness_domain().live_len(),
                fold.output_witness_len
            );
            if let Some(physical) =
                akita_types::PhysicalResponsePlan::new(&fold.params, &plan).unwrap()
            {
                assert_eq!(physical.domain(), plan.digit_witness_domain());
            }
        }
        assert!(public
            .relation_plan(public.schedule().num_fold_levels() - 1)
            .is_err());
    }
}

#[test]
fn native_stage2_reduction_matches_range_and_compression_equations() {
    use akita_params::{
        ChallengeFieldOrder, GrindingPlan, GrindingRun, GrindingSite, SumcheckProtocol,
    };
    use akita_types::{GrindingSumcheckVerifier, ProverGrinding, VerifierGrinding};
    use reference::{Stage1Reduction, Stage2Statement};
    let native = akita_gpu_prover::AkitaPlan::standard(16, 1).unwrap();
    let relation = native.relation_plan(3).unwrap();
    let layout = relation.witness_layout();
    let gpu = Gpu::new().unwrap();
    let rounds = relation.digit_witness_domain().num_vars();
    let n = 1 << rounds;
    let support = akita_types::NegativeBinarySupport::new(layout, n).unwrap();
    assert!(!support.intervals().is_empty());
    let mut digits: Vec<i8> = (0..n).map(|i| (i * 11 % 8) as i8 - 4).collect();
    for interval in support.intervals() {
        for i in interval.clone() {
            digits[i] = -((i % 2) as i8);
        }
    }
    let values: Vec<_> = digits.iter().map(|&d| F::from_i64(i64::from(d))).collect();
    let ordinary: Vec<_> = (0..n).map(|i| value(i + 7307)).collect();
    let sparse = vec![
        (0, value(7301)),
        (n / 2 + 3, value(7302)),
        (n / 2 + 3, -value(7302)),
        (layout.live_coeff_len() - 1, -value(7303)),
    ];
    let mut weights = ordinary.clone();
    for &(index, value) in &sparse {
        weights[index] += value;
    }
    let sparse_column = gpu.sparse_relation_weights(&relation, &sparse).unwrap();
    assert!(sparse_column.allocated_bytes() < 128);
    assert!(gpu
        .sparse_relation_weights(&relation, &[(n, F::one())])
        .is_err());
    let tau: Vec<_> = (0..rounds).map(|i| value(i + 7403)).collect();
    let order =
        ChallengeFieldOrder::from_field(128, 1, (-F::one()).to_canonical_u128() + 1).unwrap();
    let plan = GrindingPlan::new(
        (0..rounds)
            .map(|round| {
                GrindingRun::proof_of_work(
                    GrindingSite::SumcheckRound {
                        protocol: SumcheckProtocol::Stage2,
                        level: 3,
                        stage: 0,
                        round: round as u32,
                    },
                    4,
                    order,
                )
                .unwrap()
            })
            .collect(),
        order,
    )
    .unwrap();
    let stage1 = Stage1Reduction {
        point: tau.clone(),
        range_image: (0..n)
            .map(|i| eq_at(&tau, i) * values[i] * (values[i] + F::one()))
            .sum(),
        virtual_response: None,
    };
    let gamma = value(7507);
    let binary = value(7603);
    let linear_claim = values.iter().zip(&weights).map(|(&a, &b)| a * b).sum();
    let mut state = akita_transcript::new_prover_channel(b"metal-native-stage2");
    let mut grinding = ProverGrinding::new(&mut state, &plan);
    let reduction = gpu
        .prove_stage2(
            &gpu.digits(&digits).unwrap(),
            &[gpu.fields(&ordinary).unwrap(), sparse_column],
            &stage1,
            Stage2Statement {
                range_batching: gamma,
                linear_claim,
                binary: Some((layout, binary)),
            },
            &mut grinding,
            3,
        )
        .unwrap();
    grinding.finish().unwrap();
    let proof = state.narg_string();
    let mut state = akita_transcript::new_verifier_channel(b"metal-native-stage2", proof);
    let mut grinding = VerifierGrinding::new(&mut state, &plan);
    let mut channel =
        GrindingSumcheckVerifier::<F, F>::new(&mut grinding, SumcheckProtocol::Stage2, 3, 0);
    let replay = akita_sumcheck::verify_sumcheck_rounds::<F, F, _>(
        &mut channel,
        0,
        gamma * stage1.range_image + linear_claim,
        akita_sumcheck::SumcheckShape::new(rounds, 3).unwrap(),
    )
    .unwrap();
    let w = akita_types::stage2_w_eval::<F, F, _>(&mut grinding, 3, F::zero()).unwrap();
    assert_eq!(w, evaluate(&values, &replay.challenges));
    assert_eq!(w, reduction.witness_evaluation);
    assert_eq!(reduction.point, replay.challenges);
    let eq = tau
        .iter()
        .zip(&replay.challenges)
        .map(|(&a, &b)| (F::one() - a) * (F::one() - b) + a * b)
        .product::<F>();
    assert_eq!(
        replay.output_claim,
        gamma * eq * w * (w + F::one())
            + w * evaluate(&weights, &replay.challenges)
            + binary
                * support
                    .evaluate_restricted_equality_at_point(&tau, &replay.challenges)
                    .unwrap()
                * w
                * (w + F::one())
    );
    grinding.finish().unwrap().check_eof(state).unwrap();
}

#[test]
fn native_direct_l2_stage1_uses_its_scheduled_domain_and_message_order() {
    use akita_gpu_prover::AkitaPlan;
    use akita_params::{
        ChallengeFieldOrder, GrindingPlan, GrindingRun, GrindingSite, InnerCommitSecurityRoute,
        PhysicalL2NormProofShape, SumcheckProtocol,
    };
    use akita_types::{GrindingReplay, GrindingSumcheckVerifier, ProverGrinding, VerifierGrinding};
    use reference::PhysicalNorm;
    let public = AkitaPlan::standard(16, 1).unwrap();
    let mut candidates = Vec::new();
    for (index, fold) in public.schedule().recursive_folds.iter().enumerate() {
        let relation = public.relation_plan(index + 1).unwrap();
        if let Some(physical) =
            akita_types::PhysicalResponsePlan::new(&fold.params, &relation).unwrap()
        {
            if matches!(physical.shape(), PhysicalL2NormProofShape::Direct { .. }) {
                let InnerCommitSecurityRoute::L2 {
                    response_l2_sq_cap: cap,
                    ..
                } = fold.params.inner().matrix.security_route()
                else {
                    unreachable!()
                };
                candidates.push((index + 1, relation, physical, cap));
            }
        }
    }
    candidates.sort_by_key(|(_, relation, _, _)| relation.digit_witness_domain().domain_len());
    let (level, relation, physical, cap) = candidates
        .first()
        .expect("catalog contains direct L2 folds");
    let level = *level as u32;
    let range = relation.digit_range_plan();
    let rounds = physical.domain().num_vars();
    let order =
        ChallengeFieldOrder::from_field(128, 1, (-F::one()).to_canonical_u128() + 1).unwrap();
    let mut runs = Vec::new();
    for (stage, &arity) in range.product_stage_arities().iter().enumerate() {
        for round in 0..rounds {
            runs.push(
                GrindingRun::proof_of_work(
                    GrindingSite::SumcheckRound {
                        protocol: SumcheckProtocol::Stage1,
                        level,
                        stage: stage as u32,
                        round: round as u32,
                    },
                    (arity + 1) as u64,
                    order,
                )
                .unwrap(),
            );
        }
        runs.push(
            GrindingRun::proof_of_work(
                GrindingSite::Stage1InterstageBatch {
                    level,
                    stage: stage as u32,
                },
                8,
                order,
            )
            .unwrap(),
        );
    }
    runs.push(GrindingRun::proof_of_work(GrindingSite::L2NormMerge { level }, 2, order).unwrap());
    for round in 0..rounds {
        runs.push(
            GrindingRun::proof_of_work(
                GrindingSite::SumcheckRound {
                    protocol: SumcheckProtocol::PhysicalL2,
                    level,
                    stage: 0,
                    round: round as u32,
                },
                (range.leaf_degree() + 2) as u64,
                order,
            )
            .unwrap(),
        );
    }
    let plan = GrindingPlan::new(runs, order).unwrap();
    let gpu = Gpu::new().unwrap();
    let tau: Vec<_> = (0..rounds).map(|i| value(i + 7901)).collect();
    let mut digits = vec![0i8; physical.domain().domain_len()];
    // Place a nonzero valid digit into the first actual Z coefficient.
    let z = relation.witness_layout().units()[0].z_range().start;
    digits[z] = 1;
    let integers = physical
        .materialize_virtual_integers(physical.domain().live_len(), |offset, out| {
            for (o, &d) in out.iter_mut().zip(&digits[offset..]) {
                *o = d;
            }
            Ok(())
        })
        .unwrap();
    let norm: u128 = integers[0].iter().map(|v| v.unsigned_abs().pow(2)).sum();
    let response = gpu
        .fields(
            &integers[0]
                .iter()
                .map(|&v| F::from_i128(v))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let response = gpu.zero_extend(&response, digits.len()).unwrap();
    let mut state = akita_transcript::new_prover_channel(b"metal-native-direct-norm");
    let mut grinding = ProverGrinding::new(&mut state, &plan);
    let reduction = gpu
        .prove_stage1(
            &gpu.digits(&digits).unwrap(),
            range,
            &tau,
            Some(PhysicalNorm {
                plan: physical,
                response: &response,
                claim: norm,
                cap: *cap,
            }),
            &mut grinding,
            level,
        )
        .unwrap();
    grinding.finish().unwrap();
    let proof = state.narg_string();
    let mut state = akita_transcript::new_verifier_channel(b"metal-native-direct-norm", proof);
    let mut grinding = VerifierGrinding::new(&mut state, &plan);
    let mut equality = tau;
    let mut claim = F::zero();
    let mut weights = vec![F::one()];
    for (stage, &arity) in range.product_stage_arities().iter().enumerate() {
        let mut channel = GrindingSumcheckVerifier::<F, F>::new(
            &mut grinding,
            SumcheckProtocol::Stage1,
            level,
            stage as u32,
        );
        let replay = akita_sumcheck::verify_eq_factored_sumcheck_rounds::<F, F, _>(
            &equality,
            claim,
            akita_sumcheck::SumcheckShape::new(rounds, arity).unwrap(),
            &mut channel,
            0,
        )
        .unwrap();
        let mut children = vec![F::zero(); weights.len() * arity];
        akita_types::stage1_child_claims::<F, F, _>(
            &mut grinding,
            level,
            stage as u32,
            &mut children,
        )
        .unwrap();
        assert_eq!(
            replay.output_claim,
            children
                .chunks(arity)
                .zip(&weights)
                .map(|(c, &w)| w * c.iter().copied().product::<F>())
                .sum()
        );
        let gamma = grinding
            .grinded_ext_challenge::<F>(GrindingSite::Stage1InterstageBatch {
                level,
                stage: stage as u32,
            })
            .unwrap();
        weights = range.interstage_batch_weights(gamma, children.len());
        claim = range.batch_claims(&weights, &children).unwrap();
        equality = replay.challenges;
    }
    let decoded_norm = akita_types::l2_prefix::<F, F, _>(&mut grinding, level, 0, &mut []).unwrap();
    assert_eq!(decoded_norm, norm);
    let gamma = grinding
        .grinded_ext_challenge::<F>(GrindingSite::L2NormMerge { level })
        .unwrap();
    let mut channel = GrindingSumcheckVerifier::<F, F>::new(
        &mut grinding,
        SumcheckProtocol::PhysicalL2,
        level,
        0,
    );
    let replay = akita_sumcheck::verify_sumcheck_rounds::<F, F, _>(
        &mut channel,
        0,
        claim + gamma * F::from_u128(norm),
        akita_sumcheck::SumcheckShape::new(rounds, range.leaf_degree() + 1).unwrap(),
    )
    .unwrap();
    let mut virtuals = [F::zero()];
    akita_types::l2_virtual_evaluations::<F, F, _>(&mut grinding, level, &mut virtuals).unwrap();
    let image = akita_types::stage1_range_image::<F, F, _>(
        &mut grinding,
        level,
        range.product_stage_arities().len() as u32,
        F::zero(),
    )
    .unwrap();
    let eq = equality
        .iter()
        .zip(&replay.challenges)
        .map(|(&a, &b)| (F::one() - a) * (F::one() - b) + a * b)
        .product::<F>();
    let coefficients = range
        .batch_leaf_polynomials(&weights, &range.leaf_coeffs::<F>())
        .unwrap();
    assert_eq!(
        replay.output_claim,
        eq * range.evaluate_leaf_polynomial(&coefficients, image)
            + gamma * virtuals[0] * virtuals[0]
    );
    assert_eq!(replay.challenges, reduction.point);
    let reference: Vec<_> = integers[0].iter().map(|&v| F::from_i128(v)).collect();
    assert_eq!(virtuals[0], evaluate(&reference, &replay.challenges));
    assert_eq!(Some(virtuals[0]), reduction.virtual_response);
    assert_eq!(image, reduction.range_image);
    grinding.finish().unwrap().check_eof(state).unwrap();
}

#[test]
fn admitted_root_runs_a_t_digits_sliced_b_and_compression_without_host_witnesses() {
    let gpu = Gpu::new().unwrap();
    let plan = akita_gpu_prover::AkitaPlan::standard(16, 1).unwrap();
    let lp = &plan.schedule().root.params;
    let profile = lp.final_group().profile;
    println!(
        "root_relation={:?} A={}x{} D={} B={}x{} D={}",
        lp.ring_relation_mode,
        lp.inner().matrix.output_rank(),
        lp.inner_width(),
        lp.d_a(),
        lp.outer().matrix.output_rank(),
        lp.outer().matrix.input_width(),
        lp.outer().matrix.ring_dimension()
    );
    let keys = gpu.commitment_keys(&plan, 0).unwrap();
    let mut addresses = vec![16u8; 4096];
    addresses[0] = 2;
    addresses[4095] = 9;
    let source = gpu.one_hot(&addresses).unwrap();
    gpu.reset_metrics();
    let root = gpu.commit_witness(&keys, &source).unwrap();
    assert_eq!(gpu.metrics().host_inspected_bytes, 4);
    let d = lp.d_a();
    let m = lp.inner_width();
    let rank = lp.inner().matrix.output_rank();
    let matrix =
        akita_types::derive_public_matrix_prefix::<F>(rank * m * d, &plan.descriptor().setup_seed);
    let mut expected = vec![F::zero(); root.images.len()];
    for index in [2, 4095 * 16 + 9] {
        let block = index / (m * d);
        let column = index / d % m;
        let coefficient = index % d;
        for row in 0..rank {
            for j in 0..d {
                let a = matrix.as_field_slice()[(row * m + column) * d + j];
                expected[(block * rank + row) * d + (j + coefficient) % d] +=
                    if j + coefficient < d { a } else { -a };
            }
        }
    }
    assert_eq!(gpu.public_values(&root.images).unwrap(), expected);
    let compression = profile.try_outer_compression_plan().unwrap().unwrap();
    assert_eq!(root.outer.root.len(), compression.source_coefficients());
    assert_eq!(
        root.compression.as_ref().unwrap().stages.len(),
        compression.maps().len()
    );
    assert_eq!(
        root.compression.as_ref().unwrap().terminal.len(),
        compression.terminal_coefficients()
    );
    assert!(gpu
        .commit_witness(&keys, &gpu.digits(&[0; 32]).unwrap())
        .is_err());
}

#[test]
fn t_images_and_z_source_use_the_same_native_subring_embedding() {
    use akita_challenges::{Challenges, SparseChallenge};
    use akita_gpu_prover::{OpeningParameters, ResponseParameters};
    let gpu = Gpu::new().unwrap();
    let (degree, subring, blocks, rows) = (128, 64, 3, 4);
    let challenges = Challenges::from_sparse(
        (0..blocks)
            .map(|b| SparseChallenge {
                positions: vec![0, 11 + b as u32, 63].into(),
                coeffs: vec![1, -2, 1].into(),
            })
            .collect(),
        blocks,
        1,
    )
    .unwrap();
    let values: Vec<_> = (0..blocks * rows * degree)
        .map(|i| value(i + 8209))
        .collect();
    let source = gpu.fields(&values).unwrap();
    gpu.reset_metrics();
    let got = gpu
        .fold_images(&source, &challenges, subring, degree, rows)
        .unwrap();
    assert_eq!(gpu.metrics().host_inspected_bytes, 0);
    let mut expected = vec![F::zero(); degree * rows];
    let embedded = challenges
        .embed_subring_positions(subring, 2, degree)
        .unwrap();
    for (block, challenge) in embedded.as_slice().iter().enumerate() {
        for row in 0..rows {
            for j in 0..degree {
                for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
                    let at = j + position as usize;
                    let term = values[(block * rows + row) * degree + j]
                        * F::from_i64(i64::from(coefficient));
                    expected[row * degree + at % degree] += if at < degree { term } else { -term };
                }
            }
        }
    }
    assert_eq!(gpu.public_values(&got).unwrap(), expected);
    let digits: Vec<_> = (0..values.len()).map(|i| (i % 8) as i8 - 4).collect();
    let p = ResponseParameters {
        opening: OpeningParameters {
            degree,
            positions: rows,
            bits: 4,
            depth: 3,
        },
        coefficient_cap: 128,
        norm_cap: 1 << 32,
    };
    let source = gpu.digits(&digits).unwrap();
    let z = gpu
        .fold_subring_response(&source, &challenges, subring, p)
        .unwrap();
    let direct = gpu.fold_response(&source, embedded.as_slice(), p).unwrap();
    assert_eq!(
        gpu.public_values(&z.values).unwrap(),
        gpu.public_values(&direct.values).unwrap()
    );
    assert_eq!(z.norm, direct.norm);
    assert!(gpu
        .fold_images(&gpu.fields(&values).unwrap(), &challenges, 0, degree, rows)
        .is_err());
}

#[test]
fn recursive_commitments_use_exact_live_lengths_and_the_scheduled_payload_mode() {
    let gpu = Gpu::new().unwrap();
    let plan = akita_gpu_prover::AkitaPlan::standard(16, 1).unwrap();
    let mut saw_short_block = false;
    let mut saw_raw = false;
    let mut saw_compressed = false;
    for (index, fold) in plan.schedule().recursive_folds.iter().enumerate() {
        let level = index + 1;
        let lp = &fold.params;
        let keys = gpu.commitment_keys(&plan, level).unwrap();
        let mut digits = vec![0i8; fold.input_witness_len];
        digits[0] = -1;
        let last = digits.len() - 1;
        digits[last] = 1;
        let source = gpu.digits(&digits).unwrap();
        gpu.reset_metrics();
        let committed = gpu.commit_witness(&keys, &source).unwrap();
        assert_eq!(gpu.metrics().host_inspected_bytes, 4);
        assert_eq!(
            committed.compression.is_some(),
            lp.payload_mode.is_compressed()
        );
        saw_raw |= committed.compression.is_none();
        saw_compressed |= committed.compression.is_some();
        let d = lp.d_a();
        let m = lp.inner_width();
        let rank = lp.inner().matrix.output_rank();
        saw_short_block |= !digits.len().is_multiple_of(m * d);
        let public = akita_types::derive_public_matrix_prefix::<F>(
            rank * m * d,
            &plan.descriptor().setup_seed,
        );
        let mut expected = vec![F::zero(); committed.images.len()];
        for (at, sign) in [(0, -F::one()), (last, F::one())] {
            let block = at / (m * d);
            let column = at / d % m;
            let coefficient = at % d;
            for row in 0..rank {
                for j in 0..d {
                    let term = sign * public.as_field_slice()[(row * m + column) * d + j];
                    expected[(block * rank + row) * d + (j + coefficient) % d] +=
                        if j + coefficient < d { term } else { -term };
                }
            }
        }
        assert_eq!(gpu.public_values(&committed.images).unwrap(), expected);
        let geometry = lp.validate_commitment_request(level, 1).unwrap();
        assert_eq!(
            committed.outer.root.len(),
            geometry
                .complete_source_coefficients(lp.outer().matrix.output_rank())
                .unwrap()
        );
        let mut bad = digits;
        bad.push(0);
        assert!(gpu
            .commit_witness(&keys, &gpu.digits(&bad).unwrap())
            .is_err());
    }
    assert!(saw_short_block && saw_raw && saw_compressed);
}

#[test]
fn chunked_z_responses_aggregate_claims_and_zero_pad_only_the_short_final_block() {
    use akita_challenges::{Challenges, SparseChallenge};
    use akita_gpu_prover::{OpeningParameters, ResponseParameters};
    let gpu = Gpu::new().unwrap();
    let (d, positions, blocks, claims, subring) = (128, 4, 3, 2, 64);
    let live = blocks * positions * d - 17;
    let values: Vec<i8> = (0..live * claims).map(|i| (i * 7 % 8) as i8 - 4).collect();
    let source = gpu.digits(&values).unwrap();
    let sparse: Vec<_> = (0..blocks * claims)
        .map(|i| SparseChallenge {
            positions: vec![0, (11 + i) as u32].into(),
            coeffs: vec![1, -2].into(),
        })
        .collect();
    let challenges = Challenges::from_sparse(sparse, blocks, claims).unwrap();
    let p = ResponseParameters {
        opening: OpeningParameters {
            degree: d,
            positions,
            bits: 4,
            depth: 4,
        },
        coefficient_cap: 128,
        norm_cap: 1 << 30,
    };
    let mut sum = vec![F::zero(); d * positions];
    let embedded = challenges.embed_subring_positions(subring, 2, d).unwrap();
    for chunk in [0..1, 1..3] {
        let folded = gpu
            .fold_response_chunk(&source, &challenges, subring, p, chunk.clone())
            .unwrap();
        let mut expected = vec![F::zero(); d * positions];
        for claim in 0..claims {
            for block in chunk.clone() {
                let challenge = &embedded.as_slice()[claim * blocks + block];
                for position in 0..positions {
                    for j in 0..d {
                        let at = (block * positions + position) * d + j;
                        if at >= live {
                            continue;
                        }
                        for (&shift, &c) in challenge.positions.iter().zip(&challenge.coeffs) {
                            let out = j + shift as usize;
                            let v =
                                F::from_i64(i64::from(values[claim * live + at]) * i64::from(c));
                            expected[position * d + out % d] += if out < d { v } else { -v };
                        }
                    }
                }
            }
        }
        let got = gpu.public_values(&folded.values).unwrap();
        assert_eq!(got, expected);
        for (sum, v) in sum.iter_mut().zip(got) {
            *sum += v;
        }
    }
    let whole = gpu
        .fold_subring_response(&source, &challenges, subring, p)
        .unwrap();
    assert_eq!(gpu.public_values(&whole.values).unwrap(), sum);
    assert!(gpu
        .fold_response_chunk(&source, &challenges, subring, p, 2..4)
        .is_err());
    assert!(gpu
        .public_values(
            &gpu.fold_response_chunk(&source, &challenges, subring, p, 1..1)
                .unwrap()
                .values
        )
        .unwrap()
        .iter()
        .all(|&v| v == F::zero()));
}

#[test]
fn admitted_root_prepares_each_z_e_t_chunk_without_source_copies() {
    use akita_challenges::{Challenges, SparseChallenge};
    use akita_gpu_prover::{GroupOpening, OpeningParameters, ResponseParameters};
    let gpu = Gpu::new().unwrap();
    for claims in [1usize, 2] {
        let plan = akita_gpu_prover::AkitaPlan::standard(16, claims).unwrap();
        let lp = &plan.schedule().root.params;
        let group = lp.final_group();
        let relation = plan.relation_plan(0).unwrap();
        let addresses: Vec<_> = (0..4096 * claims)
            .map(|i| ((i * 7 + i / 4096 * 3) % 16) as u8)
            .collect();
        let source = gpu.one_hot(&addresses).unwrap();
        let keys = gpu.commitment_keys(&plan, 0).unwrap();
        let committed = gpu.commit_witness(&keys, &source).unwrap();
        let blocks = group.num_live_blocks();
        let challenges = Challenges::from_sparse(
            (0..blocks * claims)
                .map(|_| SparseChallenge {
                    positions: vec![0, 1].into(),
                    coeffs: vec![1, -1].into(),
                })
                .collect(),
            blocks,
            claims,
        )
        .unwrap();
        let point: Vec<_> = (0..16).map(|i| value(i + 8501)).collect();
        let witness = gpu
            .prepare_group(GroupOpening {
                fold: lp,
                plan: &relation,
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
                    coefficient_cap: 1 << 30,
                    norm_cap: u128::MAX,
                },
            })
            .unwrap();
        let layout = relation.witness_layout();
        let parts = witness.parts(layout, &committed).unwrap();
        assert!(gpu
            .assemble_witness(layout, relation.digit_witness_domain().domain_len(), &parts)
            .is_err());
        let body_len = layout.units().last().unwrap().t_range().end;
        let body = gpu.assemble_digits(body_len, &parts).unwrap();
        let body = gpu.public_values(&body).unwrap();
        let t = gpu.public_values(&committed.digits).unwrap();
        let t_block = t.len() / (blocks * claims);
        let e: Vec<_> = witness
            .openings
            .iter()
            .map(|o| gpu.public_values(&o.digits).unwrap())
            .collect();
        for (unit, response) in layout.units().iter().zip(&witness.responses) {
            assert_eq!(
                &body[unit.z_range()],
                gpu.public_values(&response.digits).unwrap()
            );
            for (claim, e_claim) in e.iter().enumerate() {
                let e_block = e_claim.len() / blocks;
                let count = unit.num_live_blocks() * e_block;
                let from = unit.global_block_start() * e_block;
                let to = unit.e_range().start + claim * count;
                assert_eq!(&body[to..to + count], &e_claim[from..from + count]);
                let count = unit.num_live_blocks() * t_block;
                let from = (claim * blocks + unit.global_block_start()) * t_block;
                let to = unit.t_range().start + claim * count;
                assert_eq!(&body[to..to + count], &t[from..from + count]);
            }
            if unit.num_live_blocks() == 0 {
                assert_eq!(response.norm, 0);
            }
        }
        for claim in 0..claims {
            let dense: Vec<_> = (0..65536)
                .map(|i| {
                    F::from_u64(u64::from(
                        usize::from(addresses[claim * 4096 + i / 16]) == i % 16,
                    ))
                })
                .collect();
            assert_eq!(witness.openings[claim].evaluation, evaluate(&dense, &point));
        }
    }
}

#[test]
fn compact_source_views_support_unaligned_slices_and_short_trace_opening_blocks() {
    use akita_gpu_prover::OpeningParameters;
    let gpu = Gpu::new().unwrap();
    let integers: Vec<i8> = (0..512)
        .map(|i| ((i * 11 % 255) as i16 - 127) as i8)
        .collect();
    let source = gpu.digits(&integers).unwrap();
    let slice = gpu.compact_slice(&source, 7..408).unwrap();
    assert_eq!(slice.allocated_bytes(), source.allocated_bytes());
    let point: Vec<_> = (0..9).map(|i| value(i + 8701)).collect();
    let p = OpeningParameters {
        degree: 64,
        positions: 4,
        bits: 4,
        depth: 33,
    };
    let opening = gpu.prepare_opening(&slice, &point, p, 16).unwrap();
    let values: Vec<_> = integers[7..408]
        .iter()
        .map(|&v| F::from_i64(i64::from(v)))
        .collect();
    assert_eq!(opening.evaluation, evaluate(&values, &point));
    assert_eq!(opening.rows.len(), 2 * 64);
    assert_eq!(opening.digits.len(), opening.rows.len() * p.depth);
    let point: Vec<_> = (0..6).map(|i| value(i + 8803)).collect();
    let slice = gpu.compact_slice(&source, 5..69).unwrap();
    let opening = gpu
        .prepare_opening(&slice, &point, OpeningParameters { positions: 1, ..p }, 16)
        .unwrap();
    assert_eq!(
        opening.evaluation,
        evaluate(
            &integers[5..69]
                .iter()
                .map(|&v| F::from_i64(i64::from(v)))
                .collect::<Vec<_>>(),
            &point
        )
    );
}

#[test]
fn every_recursive_final_group_prepares_its_native_body_for_packing_and_trace_openings() {
    use akita_challenges::{Challenges, SparseChallenge};
    use akita_gpu_prover::{GroupOpening, OpeningParameters, ResponseParameters};
    let gpu = Gpu::new().unwrap();
    let plan = akita_gpu_prover::AkitaPlan::standard(16, 1).unwrap();
    let mut packing = false;
    let mut trace = false;
    for (index, fold) in plan.schedule().recursive_folds.iter().enumerate() {
        let lp = &fold.params;
        let group = lp.final_group();
        let relation = plan.relation_plan(index + 1).unwrap();
        let mut values = vec![0i8; fold.input_witness_len];
        values[0] = 1;
        let last = values.len() - 1;
        values[last] = -1;
        let source = gpu.digits(&values).unwrap();
        let keys = gpu.commitment_keys(&plan, index + 1).unwrap();
        let committed = gpu.commit_witness(&keys, &source).unwrap();
        let challenges = Challenges::from_sparse(
            (0..group.num_live_blocks())
                .map(|_| SparseChallenge {
                    positions: vec![0, 1].into(),
                    coeffs: vec![1, -1].into(),
                })
                .collect(),
            group.num_live_blocks(),
            1,
        )
        .unwrap();
        let point: Vec<_> = (0..values.len().next_power_of_two().ilog2() as usize)
            .map(|i| value(i + 8903))
            .collect();
        let witness = gpu
            .prepare_group(GroupOpening {
                fold: lp,
                plan: &relation,
                group: lp.groups().len() - 1,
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
                    coefficient_cap: 1 << 30,
                    norm_cap: u128::MAX,
                },
            })
            .unwrap();
        let parts = witness
            .parts(relation.witness_layout(), &committed)
            .unwrap();
        assert_eq!(
            parts.iter().map(|part| part.range.len()).sum::<usize>(),
            relation
                .witness_layout()
                .units_for_group(lp.groups().len() - 1)
                .unwrap()
                .map(|unit| unit.z_range().len() + unit.e_range().len() + unit.t_range().len())
                .sum::<usize>()
        );
        assert_eq!(
            witness.openings[0].evaluation,
            eq_at(&point, 0) - eq_at(&point, last)
        );
        assert_eq!(
            witness.norm,
            witness.responses.iter().map(|r| r.norm).sum::<u128>()
        );
        match group.opening_method() {
            akita_params::OpeningMethod::EvaluationTrace => trace = true,
            akita_params::OpeningMethod::SubringCoefficientPacking { .. } => packing = true,
        }
    }
    assert!(packing && trace);
}

#[test]
fn native_group_quotients_preserve_a_b_and_consistency_signs_and_role_dimensions() {
    use akita_challenges::{Challenges, SparseChallenge};
    use akita_gpu_prover::{GroupOpening, OpeningParameters, ResponseParameters};
    let gpu = Gpu::new().unwrap();
    let public = akita_gpu_prover::AkitaPlan::standard(16, 1).unwrap();
    // Include mandatory coefficient packing and the later base-field trace route.
    for level in [0, 2] {
        let fold = if level == 0 {
            &public.schedule().root
        } else {
            &public.schedule().recursive_folds[level - 1]
        };
        let lp = &fold.params;
        let group = lp.final_group();
        let relation = public.relation_plan(level).unwrap();
        let len = fold.input_witness_len;
        let source = if level == 0 {
            let mut addresses = vec![16u8; len / 16];
            addresses[0] = 3;
            *addresses.last_mut().unwrap() = 11;
            gpu.one_hot(&addresses).unwrap()
        } else {
            let mut digits = vec![0i8; len];
            digits[3] = 1;
            digits[len - 5] = -1;
            gpu.digits(&digits).unwrap()
        };
        let committed = gpu
            .commit_witness(&gpu.commitment_keys(&public, level).unwrap(), &source)
            .unwrap();
        let blocks = group.num_live_blocks();
        let challenges = Challenges::from_sparse(
            (0..blocks)
                .map(|b| SparseChallenge {
                    positions: vec![0, (7 + b % 23) as u32].into(),
                    coeffs: vec![1, -1].into(),
                })
                .collect(),
            blocks,
            1,
        )
        .unwrap();
        let point: Vec<_> = (0..len.next_power_of_two().ilog2() as usize)
            .map(|i| value(i + 9101))
            .collect();
        let witness = gpu
            .prepare_group(GroupOpening {
                fold: lp,
                plan: &relation,
                group: lp.groups().len() - 1,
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
                    coefficient_cap: 1 << 30,
                    norm_cap: u128::MAX,
                },
            })
            .unwrap();
        let keys = gpu
            .group_relation_keys(&group, public.descriptor())
            .unwrap();
        gpu.reset_metrics();
        let quotients = gpu
            .group_quotients(&keys, &witness, &committed, &challenges)
            .unwrap();
        assert_eq!(gpu.metrics().host_inspected_bytes, 0);
        let d = lp.d_a();
        let rows = group.a_rows_len();
        let width = group.a_col_len();
        let matrix = akita_types::derive_public_matrix_prefix::<F>(
            rows * width * d,
            &public.descriptor().setup_seed,
        );
        let subring = match group.opening_method() {
            akita_params::OpeningMethod::EvaluationTrace => d,
            akita_params::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => challenge_subring_dimension,
        };
        let embedded = challenges
            .embed_subring_positions(subring, d / subring, d)
            .unwrap();
        let t = gpu.public_values(&committed.images).unwrap();
        let mut t_high = vec![F::zero(); rows * d];
        let mut expected_a = vec![F::zero(); rows * d];
        for (block, challenge) in embedded.as_slice().iter().enumerate() {
            for row in 0..rows {
                for (&shift, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
                    for i in 0..shift as usize {
                        t_high[row * d + i] += t[(block * rows + row) * d + d - shift as usize + i]
                            * F::from_i64(i64::from(coefficient));
                    }
                }
            }
        }
        let mut z = vec![F::zero(); width * d];
        for response in &witness.responses {
            for (sum, v) in z
                .iter_mut()
                .zip(gpu.public_values(&response.values).unwrap())
            {
                *sum += v;
            }
        }
        // Independent ordinary products; exploit only the chosen sparse Z input.
        for row in 0..rows {
            for col in 0..width {
                for j in 0..d {
                    if z[col * d + j] == F::zero() {
                        continue;
                    }
                    for i in d - j..d {
                        expected_a[row * d + i + j - d] -=
                            matrix.as_field_slice()[(row * width + col) * d + i] * z[col * d + j];
                    }
                }
            }
        }
        for (value, high) in expected_a.iter_mut().zip(t_high) {
            *value += high;
        }
        assert_eq!(gpu.public_values(&quotients.inner).unwrap(), expected_a);
        let mut expected_consistency = vec![F::zero(); subring];
        let e = gpu.public_values(&witness.openings[0].rows).unwrap();
        for (block, challenge) in challenges.as_slice().iter().enumerate() {
            for (&shift, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
                for i in 0..shift as usize {
                    expected_consistency[i] += e[block * subring + subring - shift as usize + i]
                        * F::from_i64(i64::from(coefficient));
                }
            }
        }
        assert_eq!(
            gpu.public_values(&quotients.consistency.quotient).unwrap(),
            expected_consistency
        );
        let b = group.profile.outer.matrix;
        let d_b = b.ring_dimension();
        let b_matrix = akita_types::derive_public_matrix_prefix::<F>(
            b.output_rank() * b.input_width() * d_b,
            &public.descriptor().setup_seed,
        );
        let t = gpu.public_values(&committed.outer.input).unwrap();
        let batches = t.len() / (b.input_width() * d_b);
        let mut expected_b = vec![F::zero(); batches * b.output_rank() * d_b];
        for batch in 0..batches {
            for row in 0..b.output_rank() {
                for col in 0..b.input_width() {
                    for j in 0..d_b {
                        let v = t[(batch * b.input_width() + col) * d_b + j];
                        if v == F::zero() {
                            continue;
                        }
                        for i in d_b - j..d_b {
                            expected_b[(batch * b.output_rank() + row) * d_b + i + j - d_b] +=
                                b_matrix.as_field_slice()[(row * b.input_width() + col) * d_b + i]
                                    * v;
                        }
                    }
                }
            }
        }
        assert_eq!(gpu.public_values(&quotients.outer).unwrap(), expected_b);
    }
}

#[test]
fn complete_recursive_witness_includes_all_native_quotient_and_compression_spans() {
    use akita_challenges::{Challenges, SparseChallenge};
    use akita_gpu_prover::{GroupMaterial, GroupOpening, OpeningParameters, ResponseParameters};
    let gpu = Gpu::new().unwrap();
    let public = akita_gpu_prover::AkitaPlan::standard(16, 1).unwrap();
    for level in [0, 2, 4] {
        let fold = if level == 0 {
            &public.schedule().root
        } else {
            &public.schedule().recursive_folds[level - 1]
        };
        let lp = &fold.params;
        // Setup-prefix groups require their own public-source preparation.
        assert_eq!(lp.groups().len(), 1);
        let group = lp.final_group();
        let plan = public.relation_plan(level).unwrap();
        let source = if level == 0 {
            let mut addresses = vec![16u8; fold.input_witness_len / 16];
            addresses[0] = 3;
            *addresses.last_mut().unwrap() = 11;
            gpu.one_hot(&addresses).unwrap()
        } else {
            let mut digits = vec![0i8; fold.input_witness_len];
            digits[3] = 1;
            let last = digits.len() - 1;
            digits[last] = -1;
            gpu.digits(&digits).unwrap()
        };
        let committed = gpu
            .commit_witness(&gpu.commitment_keys(&public, level).unwrap(), &source)
            .unwrap();
        let blocks = group.num_live_blocks();
        let challenges = if level == 0 {
            use akita_challenges::{FoldDraw, ProverFoldDraw};
            let mut channel = akita_transcript::new_prover_channel(b"gpu-complete-root-relation");
            ProverFoldDraw::new(&mut channel, 0, 0)
                .draw_fold_challenges(&group.fold_challenge_family().unwrap(), blocks, 1)
                .unwrap()
                .unwrap()
        } else {
            Challenges::from_sparse(
                (0..blocks)
                    .map(|_| SparseChallenge {
                        positions: vec![0, 7].into(),
                        coeffs: vec![1, -1].into(),
                    })
                    .collect(),
                blocks,
                1,
            )
            .unwrap()
        };
        let point: Vec<_> = (0..fold.input_witness_len.next_power_of_two().ilog2() as usize)
            .map(|i| value(i + 9403))
            .collect();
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
                    coefficient_cap: 1 << 30,
                    norm_cap: u128::MAX,
                },
            })
            .unwrap();
        let q = if lp.ring_relation_mode == akita_params::RingRelationMode::QuotientLift {
            Some(
                gpu.group_quotients(
                    &gpu.group_relation_keys(&group, public.descriptor())
                        .unwrap(),
                    &witness,
                    &committed,
                    &challenges,
                )
                .unwrap(),
            )
        } else {
            None
        };
        let keys = gpu
            .fold_relation_keys(lp, &plan, public.descriptor())
            .unwrap();
        gpu.reset_metrics();
        let complete = gpu
            .assemble_recursive(
                lp,
                &plan,
                &keys,
                &[GroupMaterial {
                    witness: &witness,
                    commitment: &committed,
                    quotients: q.as_ref(),
                }],
            )
            .unwrap();
        // Only bounded decomposition carry flags are inspected by this pipeline.
        assert!(gpu.metrics().host_inspected_bytes < 128);
        assert_eq!(complete.source.len(), fold.output_witness_len);
        assert_eq!(
            complete.domain.len(),
            plan.digit_witness_domain().domain_len()
        );
        assert_eq!(
            complete.compression.is_some(),
            lp.payload_mode.is_compressed()
        );
        for compression in committed
            .compression
            .iter()
            .chain(complete.compression.iter())
        {
            assert!(compression
                .stages
                .iter()
                .all(|stage| stage.quotient.is_some()
                    == (lp.ring_relation_mode == akita_params::RingRelationMode::QuotientLift)));
        }
        let digits = gpu.public_values(&complete.domain).unwrap();
        assert!(digits[complete.source.len()..]
            .iter()
            .all(|&v| v == F::zero()));
        if level == 0 {
            use akita_params::{BasisMode, OpeningMethod, SubringCoefficientPackingGeometry};
            use akita_types::{
                AkitaExpandedSetup, CoefficientPackingBatchSemanticInputs,
                CoefficientPackingChallenges, PreparedSubringCoefficientPackingPoint,
                RingRelationGroupOpening, RingRelationInstance, RingVec,
            };
            let batch = lp
                .opening_layout_for_final_group(group.profile.group)
                .unwrap();
            let OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: subring,
            } = group.opening_method()
            else {
                unreachable!()
            };
            let geometry =
                SubringCoefficientPackingGeometry::try_new(1, lp.d_a(), subring).unwrap();
            let prepared = PreparedSubringCoefficientPackingPoint::new(
                geometry,
                BasisMode::Lagrange,
                source.len() / lp.d_a(),
                group.num_positions_per_block(),
                point.len(),
                &point,
            )
            .unwrap();
            let f = gpu
                .public_values(&committed.compression.as_ref().unwrap().terminal)
                .unwrap();
            let h = gpu
                .public_values(&complete.compression.as_ref().unwrap().terminal)
                .unwrap();
            let rhs = akita_types::assemble_compressed_relation_rhs(
                plan.relation_witness_geometry().rhs_layout(),
                &[&f],
                &h,
            )
            .unwrap();
            let mut row = vec![F::zero(); lp.d_a()];
            row[0] = F::one();
            let instance = RingRelationInstance::new(
                vec![RingRelationGroupOpening::coefficient_packing(
                    CoefficientPackingChallenges::new(geometry, challenges.clone()).unwrap(),
                )],
                1,
                batch.clone(),
                vec![F::one()],
                RingVec::from_coeffs_with_ring_dim(row, lp.d_a()).unwrap(),
                rhs,
                lp.role_dims(),
            )
            .unwrap();
            let descriptor = public.descriptor().clone();
            let matrix = akita_types::derive_public_matrix_prefix::<F>(
                descriptor.num_field_elements,
                &descriptor.setup_seed,
            );
            let setup =
                AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix);
            let tau: Vec<_> = (0..plan.relation_row_index_num_vars().unwrap())
                .map(|i| value(10601 + i))
                .collect();
            let alpha = value(10703);
            let points = [(0, &prepared)];
            let claim = [F::one()];
            let inputs = || CoefficientPackingBatchSemanticInputs {
                level_params: lp,
                opening_batch: &batch,
                relation_plan: &plan,
                relation: &instance,
                prepared_points: &points,
                alpha,
                tau1: &tau,
                claim_coefficients: &claim,
            };
            let semantics =
                akita_types::prepare_coefficient_packing_batch_semantics(inputs()).unwrap();
            let expected = akita_types::relation_claim_from_compressed_rhs_extension::<F, F>(
                plan.relation_witness_geometry().rhs_layout(),
                &tau,
                alpha,
                instance.rhs(),
            )
            .unwrap()
                + semantics.groups()[0].scalar_claim_weight() * witness.openings[0].evaluation;
            let weights = gpu.quotient_packing_weights(&setup, inputs()).unwrap();
            assert_eq!(weights.len(), 3);
            let actual: F = weights
                .iter()
                .map(|weight| {
                    gpu.public_values(weight)
                        .unwrap()
                        .iter()
                        .zip(&digits)
                        .map(|(&a, &b)| a * b)
                        .sum::<F>()
                })
                .sum();
            assert_eq!(
                actual, expected,
                "complete root relation must match native public RHS"
            );
        }
        let decoded: Vec<i8> = digits
            .iter()
            .map(|&v| {
                let unsigned = v.to_canonical_u128();
                if unsigned < 128 {
                    unsigned as i8
                } else {
                    -((-v).to_canonical_u128() as i8)
                }
            })
            .collect();
        for layer in plan.witness_layout().compression_layers() {
            for (_, span) in layer.f_spans() {
                assert!(decoded[span.range()].iter().all(|&d| d == 0 || d == -1));
            }
            assert!(decoded[layer.h_span().range()]
                .iter()
                .all(|&d| d == 0 || d == -1));
        }
        if let Some(native) = akita_types::PhysicalResponsePlan::new(lp, &plan).unwrap() {
            let physical = gpu
                .physical_response(&complete.domain, lp, &plan)
                .unwrap()
                .unwrap();
            let reference = native
                .materialize_virtual_integers(
                    plan.witness_layout().live_coeff_len(),
                    |start, out| {
                        out.copy_from_slice(&decoded[start..start + out.len()]);
                        Ok(())
                    },
                )
                .unwrap();
            let expected: Vec<_> = reference[0]
                .iter()
                .map(|&v| F::from_i128(v))
                .chain(std::iter::repeat(F::zero()))
                .take(complete.domain.len())
                .collect();
            assert_eq!(gpu.public_values(&physical).unwrap(), expected);
            assert_eq!(
                reference[0]
                    .iter()
                    .map(|v| v.unsigned_abs().pow(2))
                    .sum::<u128>(),
                witness.norm
            );
        } else {
            assert!(gpu
                .physical_response(&complete.domain, lp, &plan)
                .unwrap()
                .is_none());
        }
    }
}

#[test]
fn full_field_ring_products_use_exact_small_digit_convolutions() {
    let gpu = Gpu::new().unwrap();
    for degree in [4, 32, 256] {
        let (rows, cols, batches) = (2, 3, 2);
        let matrix: Vec<_> = (0..rows * cols * degree).map(|i| -value(i + 1)).collect();
        let input: Vec<_> = (0..batches * cols * degree)
            .map(|i| match i % 6 {
                0 => F::zero(),
                1 => -F::one(),
                2 => F::from_u128(1u128 << 127),
                3 => -F::from_u128(1u128 << 126),
                _ => value(i + 7),
            })
            .collect();
        let key = gpu.ring_key(&matrix, rows, cols, degree).unwrap();
        let source = gpu.fields(&input).unwrap();
        let before = gpu.metrics().host_inspected_bytes;
        let result = gpu.field_ring_product(&key, &source).unwrap();
        assert_eq!(gpu.metrics().host_inspected_bytes - before, 4);
        let mut expected = vec![F::zero(); batches * rows * degree];
        for b in 0..batches {
            for r in 0..rows {
                for c in 0..cols {
                    for i in 0..degree {
                        for j in 0..degree {
                            let product = matrix[(r * cols + c) * degree + i]
                                * input[(b * cols + c) * degree + j];
                            let target = (b * rows + r) * degree + (i + j) % degree;
                            if i + j < degree {
                                expected[target] += product;
                            } else {
                                expected[target] -= product;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            gpu.public_values(&result).unwrap(),
            expected,
            "degree {degree}"
        );
        assert!(gpu.inner_commit(&key, &source).is_err());
    }
}

#[test]
fn native_packing_weights_remain_factored_and_fold_like_the_exact_event_table() {
    use akita_params::{RelationQuotientLayout, SisModulusProfileId};
    use akita_types::{coefficient_packing_fixture, CoefficientPackingBatchSemanticInputs};
    let gpu = Gpu::new().unwrap();
    let fixture = coefficient_packing_fixture::<F, F>(
        SisModulusProfileId::Q128OffsetA7F7,
        128,
        64,
        64,
        4,
        2,
        9,
        2,
        2,
    );
    let plan = &fixture.relation_plan;
    assert!(matches!(
        plan.witness_layout().relation_quotient_layout(),
        RelationQuotientLayout::QuotientLift { .. }
    ));
    let prepared = [(0, &fixture.prepared_point)];
    for alpha in [F::zero(), F::one(), value(10103)] {
        let inputs = || CoefficientPackingBatchSemanticInputs {
            level_params: &fixture.params,
            opening_batch: &fixture.opening_batch,
            relation_plan: plan,
            relation: &fixture.relation,
            prepared_points: &prepared,
            alpha,
            tau1: &fixture.tau1,
            claim_coefficients: &fixture.claim_coefficients,
        };
        let semantics = akita_types::prepare_coefficient_packing_batch_semantics(inputs()).unwrap();
        let events: Vec<_> = semantics
            .groups()
            .iter()
            .flat_map(|group| {
                akita_types::coefficient_packing_relation_events::<F, F>(group).unwrap()
            })
            .collect();
        let n = plan.digit_witness_domain().domain_len();
        let block = plan
            .relation_address_geometry()
            .relation_coefficient_block_len();
        let mut powers = vec![F::one(); n];
        for i in 1..n {
            powers[i] = powers[i - 1] * alpha;
        }
        let mut expected = vec![F::zero(); n];
        for event in &events {
            for (i, destination) in expected[event.physical_coefficients()]
                .iter_mut()
                .enumerate()
            {
                *destination += event.scalar() * powers[event.alpha_exponent_start() + i];
            }
        }
        let weights = gpu.packing_weights(inputs(), &[]).unwrap();
        assert_eq!(weights.allocated_bytes(), (block + n / block) * 16);
        assert_eq!(gpu.public_values(&weights).unwrap(), expected);
        let digits: Vec<_> = (0..n).map(|i| (i % 8) as i8 - 4).collect();
        let field: Vec<_> = digits.iter().map(|&v| F::from_i64(v.into())).collect();
        check(
            &gpu,
            vec![gpu.digits(&digits).unwrap(), weights],
            &[field, expected],
            &[Term::new(F::one(), &[0, 1]).unwrap()],
            false,
        );
        let bad = akita_types::RelationWeightEvent::new(
            n..n + block,
            0,
            F::one(),
            akita_types::RelationWeightContribution::Constraint,
        )
        .unwrap();
        assert!(gpu.relation_power_weights(plan, alpha, &[bad]).is_err());
    }
    let reduced = akita_gpu_prover::AkitaPlan::standard(16, 1)
        .unwrap()
        .relation_plan(2)
        .unwrap();
    assert!(gpu.relation_power_weights(&reduced, F::one(), &[]).is_err());
}

#[test]
fn native_compression_weight_table_is_consumed_as_a_sparse_public_polynomial() {
    use akita_challenges::{FoldDraw, ProverFoldDraw};
    use akita_params::{BasisMode, OpeningMethod, SubringCoefficientPackingGeometry};
    use akita_types::{
        AkitaExpandedSetup, CoefficientPackingBatchSemanticInputs, CoefficientPackingChallenges,
        PreparedSubringCoefficientPackingPoint, RingRelationGroupOpening, RingRelationInstance,
        RingVec,
    };
    let gpu = Gpu::new().unwrap();
    let native = akita_gpu_prover::AkitaPlan::standard(16, 1).unwrap();
    let fold = &native.schedule().root.params;
    let group = fold.final_group();
    let plan = native.relation_plan(0).unwrap();
    let batch = fold
        .opening_layout_for_final_group(group.profile.group)
        .unwrap();
    let d = group.profile.inner.matrix.ring_dimension();
    let OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: subring,
    } = group.opening_method()
    else {
        panic!("expected packing root")
    };
    let geometry = SubringCoefficientPackingGeometry::try_new(1, d, subring).unwrap();
    let point: Vec<_> = (0..16).map(|i| value(10301 + i)).collect();
    let prepared = PreparedSubringCoefficientPackingPoint::new(
        geometry,
        BasisMode::Lagrange,
        (1 << 16) / d,
        group.num_positions_per_block(),
        16,
        &point,
    )
    .unwrap();
    let mut channel = akita_transcript::new_prover_channel(b"gpu-native-compression-weights");
    let challenges = ProverFoldDraw::new(&mut channel, 0, 0)
        .draw_fold_challenges(
            &group.fold_challenge_family().unwrap(),
            group.num_live_blocks(),
            1,
        )
        .unwrap()
        .unwrap();
    let mut row = vec![F::zero(); d];
    row[0] = F::one();
    let instance = RingRelationInstance::new(
        vec![RingRelationGroupOpening::coefficient_packing(
            CoefficientPackingChallenges::new(geometry, challenges).unwrap(),
        )],
        1,
        batch.clone(),
        vec![F::one()],
        RingVec::from_coeffs_with_ring_dim(row, d).unwrap(),
        RingVec::from_coeffs(vec![
            F::zero();
            akita_types::relation_rhs_coeff_len(
                plan.relation_witness_geometry().rhs_layout()
            )
            .unwrap()
        ]),
        fold.role_dims(),
    )
    .unwrap();
    let descriptor = native.descriptor().clone();
    let matrix = akita_types::derive_public_matrix_prefix::<F>(
        descriptor.num_field_elements,
        &descriptor.setup_seed,
    );
    let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix);
    let tau: Vec<_> = (0..plan.relation_row_index_num_vars().unwrap())
        .map(|i| value(10403 + i))
        .collect();
    let points = [(0, &prepared)];
    let claim = [F::one()];
    let alpha = value(10501);
    let inputs = CoefficientPackingBatchSemanticInputs {
        level_params: fold,
        opening_batch: &batch,
        relation_plan: &plan,
        relation: &instance,
        prepared_points: &points,
        alpha,
        tau1: &tau,
        claim_coefficients: &claim,
    };
    let reference = akita_types::build_compression_relation_weights(
        &setup,
        &instance,
        alpha,
        fold,
        &tau,
        plan.witness_layout(),
        plan.relation_address_geometry()
            .outgoing_witness_ring_dimension(),
        plan.digit_witness_domain().domain_len(),
    )
    .unwrap();
    let entries = reference.into_sparse_entries().unwrap();
    let weights = gpu.compression_weights(&setup, &inputs).unwrap();
    let mut expected = vec![F::zero(); weights.len()];
    for (index, value) in entries {
        expected[index] += value;
    }
    assert_eq!(gpu.public_values(&weights).unwrap(), expected);
    assert!(weights.allocated_bytes() < expected.len() * 16);
    // Complete cancellation must retain a valid zero polynomial and zero count.
    let zero = gpu
        .sparse_relation_weights(&plan, &[(0, alpha), (0, -alpha)])
        .unwrap();
    assert!(gpu
        .public_values(&zero)
        .unwrap()
        .iter()
        .all(|x| *x == F::zero()));
}
