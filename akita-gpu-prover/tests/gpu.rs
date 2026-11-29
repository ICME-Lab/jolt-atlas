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
