#![cfg(target_os = "macos")]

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
