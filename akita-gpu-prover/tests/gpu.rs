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
        let prepared = gpu.prepare_opening(&source, &point, p).unwrap();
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
            .prepare_opening(&source, &point[..point.len() - 1], p)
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
