#![cfg(target_os = "macos")]
use akita_gpu_prover::{Error, Gpu, Tensor, F};
fn fields(raw: &[u32]) -> Vec<F> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|w| {
            F::from_u128(
                w[0] as u128
                    | ((w[1] as u128) << 32)
                    | ((w[2] as u128) << 64)
                    | ((w[3] as u128) << 96),
            )
        })
        .collect()
}
fn integers(raw: &[u32]) -> Vec<i32> {
    raw.iter().map(|&x| x as i32).collect()
}
#[test]
fn projection_range_and_ring_commit_share_one_submission() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let x = p.integers(&[3, -2, 5, 7, 8, -9, 2, 1]).unwrap();
    let w = p.integers(&[4, 2, -1, 3, 2, 0, 1, 2]).unwrap();
    let bias = p.integers(&[5, 3]).unwrap();
    let y = p.projection(x, w, bias, [2, 4, 2], 2).unwrap();
    let addresses = p.range_addresses(y.values, 5).unwrap();
    let matrix: Vec<_> = (0..128).map(|i| F::from_u64(i as u64 + 1)).collect();
    let key_data = p.fields(&matrix).unwrap();
    let key = p.ring_key(key_data, 1, 2, 64).unwrap();
    let image = p.ring_commit(&key, addresses).unwrap();
    let got = p
        .execute(&[y.values, y.remainders, addresses, image])
        .unwrap();
    assert_eq!(got.submissions, 1);
    assert_eq!(got.dispatches, 5);
    let expected = [11, 9, 8, 8];
    assert_eq!(integers(&got.outputs[0]), expected);
    assert_eq!(
        fields(&got.outputs[1]),
        [
            F::from_u64(0),
            F::from_u64(1),
            F::from_u64(3),
            F::from_u64(0)
        ]
    );
    let addr: Vec<_> = expected
        .into_iter()
        .flat_map(|x| [(x & 15) as usize, (x >> 4) as usize])
        .collect();
    let source: Vec<_> = (0..128)
        .map(|i| F::from_u64(u64::from(addr[i / 16] == i % 16)))
        .collect();
    assert_eq!(
        fields(&got.outputs[3]),
        convolution(&matrix, &source, 1, 2, 64)
    );
}
fn convolution(matrix: &[F], source: &[F], rows: usize, columns: usize, n: usize) -> Vec<F> {
    let batches = source.len() / (columns * n);
    let mut result = vec![F::zero(); batches * rows * n];
    for batch in 0..batches {
        for r in 0..rows {
            for col in 0..columns {
                for i in 0..n {
                    for j in 0..n {
                        let v = matrix[(r * columns + col) * n + i]
                            * source[(batch * columns + col) * n + j];
                        let at = (batch * rows + r) * n + (i + j) % n;
                        result[at] += if i + j < n { v } else { -v };
                    }
                }
            }
        }
    }
    result
}
#[test]
fn crt_handles_full_field_keys_negative_digits_and_multiple_tiles() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let (rows, columns, n, batches) = (5, 17, 8, 2);
    let matrix: Vec<_> = (0..rows * columns * n)
        .map(|i| {
            if i % 2 == 0 {
                F::from_u128((1u128 << 127) + i as u128 * 991)
            } else {
                -F::from_u64(i as u64 + 1)
            }
        })
        .collect();
    let source: Vec<i8> = (0..batches * columns * n)
        .map(|i| (i % 251) as i16 - 125)
        .map(|i| i as i8)
        .collect();
    let m = p.fields(&matrix).unwrap();
    let k = p.ring_key(m, rows, columns, n).unwrap();
    let s = p.digits(&source).unwrap();
    let y = p.ring_commit(&k, s).unwrap();
    let got = p.execute(&[y]).unwrap();
    let expected = convolution(
        &matrix,
        &source
            .iter()
            .map(|&x| F::from_i64(x as i64))
            .collect::<Vec<_>>(),
        rows,
        columns,
        n,
    );
    assert_eq!(fields(&got.outputs[0]), expected);
    assert_eq!(got.submissions, 1);
}
#[test]
fn onehot_and_signed_digit_ring_images_match_for_large_degree() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let n = 1024;
    let addresses: Vec<_> = (0..n / 16).map(|i| (i % 17) as u8).collect();
    let expanded: Vec<_> = (0..n)
        .map(|i| i8::from(addresses[i / 16] as usize == i % 16))
        .collect();
    let matrix: Vec<_> = (0..n).map(|i| F::from_i64(i as i64 - 600)).collect();
    let m = p.fields(&matrix).unwrap();
    let k = p.ring_key(m, 1, 1, n).unwrap();
    let a = p.addresses(&addresses).unwrap();
    let b = p.digits(&expanded).unwrap();
    let x = p.ring_commit(&k, a).unwrap();
    let y = p.ring_commit(&k, b).unwrap();
    let got = p.execute(&[x, y]).unwrap();
    assert_eq!(got.outputs[0], got.outputs[1]);
    assert_eq!(
        fields(&got.outputs[0]),
        convolution(
            &matrix,
            &expanded
                .iter()
                .map(|&x| F::from_i64(x as i64))
                .collect::<Vec<_>>(),
            1,
            1,
            n
        )
    );
}
#[test]
fn integer_projection_keeps_i128_cancellation_and_floor_remainders() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let m = i32::MAX;
    let x = p.integers(&[m, m, m, m, m, m, -3, 1]).unwrap();
    let w = p.integers(&[m, m, m, -m, -m, -m, 1, 1]).unwrap();
    let b = p.integers(&[0]).unwrap();
    let y = p.projection(x, w, b, [1, 8, 1], 1).unwrap();
    let got = p.execute(&[y.values, y.remainders]).unwrap();
    assert_eq!(integers(&got.outputs[0]), [-1]);
    assert_eq!(fields(&got.outputs[1]), [F::zero()]);
    let mut p = gpu.program().unwrap();
    let x = p.integers(&[-3]).unwrap();
    let w = p.integers(&[1]).unwrap();
    let b = p.integers(&[0]).unwrap();
    let y = p.projection(x, w, b, [1, 1, 1], 1).unwrap();
    let got = p.execute(&[y.values, y.remainders]).unwrap();
    assert_eq!(integers(&got.outputs[0]), [-2]);
    assert_eq!(fields(&got.outputs[1]), [F::one()]);
}
#[test]
fn arithmetic_failures_reject_the_whole_program() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let x = p.integers(&[i32::MAX]).unwrap();
    let w = p.integers(&[2]).unwrap();
    let b = p.integers(&[0]).unwrap();
    let y = p.projection(x, w, b, [1, 1, 1], 0).unwrap();
    assert!(matches!(p.execute(&[y.values]), Err(Error::Arithmetic(1))));
    let mut p = gpu.program().unwrap();
    let x = p.integers(&[32]).unwrap();
    let a = p.range_addresses(x, 5).unwrap();
    assert!(matches!(p.execute(&[a]), Err(Error::Arithmetic(4))));
}
#[test]
fn lookup_linear_fold_and_quadratic_messages_remain_on_device() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let source: Vec<_> = (0..1024).map(|i| (i % 23) - 11).collect();
    let input = p.integers(&source).unwrap();
    let lut = p.integers(&[2, 3, 5, 7, 11]).unwrap();
    let table = p.lookup(input, lut, -2).unwrap();
    let factors = p.fields(&[F::from_u64(3), F::from_u64(5)]).unwrap();
    let y = p.linear(input, table, factors).unwrap();
    let r = F::from_u64(17);
    let challenge = p.fields(&[r]).unwrap();
    let folded = p.fold(y, challenge).unwrap();
    let q = p.quadratic_coefficients(y, table).unwrap();
    let got = p.execute(&[y, folded, q]).unwrap();
    let expected: Vec<_> = source
        .iter()
        .map(|&x| {
            let tab = [2, 3, 5, 7, 11][(x + 2).clamp(0, 4) as usize];
            F::from_i64(x as i64) * F::from_u64(3) + F::from_u64(tab) * F::from_u64(5)
        })
        .collect();
    assert_eq!(fields(&got.outputs[0]), expected);
    let bound: Vec<_> = expected
        .as_chunks::<2>()
        .0
        .iter()
        .map(|a| a[0] + r * (a[1] - a[0]))
        .collect();
    assert_eq!(fields(&got.outputs[1]), bound);
    let coeff = fields(&got.outputs[2]);
    let mut full = [F::zero(); 3];
    for group in coeff.as_chunks::<3>().0.iter() {
        for j in 0..3 {
            full[j] += group[j];
        }
    }
    let mut sum = F::zero();
    for (i, &x) in source.iter().enumerate() {
        let tab = [2, 3, 5, 7, 11][(x + 2).clamp(0, 4) as usize];
        sum += expected[i] * F::from_u64(tab);
    }
    assert_eq!(full[0] + full[0] + full[1] + full[2], sum);
    assert_eq!(got.submissions, 1);
}
#[test]
fn foreign_handles_and_bad_dimensions_are_rejected_before_recording() {
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let mut other = gpu.program().unwrap();
    let a = p.integers(&[1]).unwrap();
    let b = other.integers(&[2]).unwrap();
    assert!(p.add(a, b).is_err());
    let c = p.integers(&[1, 2]).unwrap();
    assert!(p.add(a, c).is_err());
    assert!(p.addresses(&[17]).is_err());
    assert!(p.range_addresses(a, 32).is_err());
    let _: Tensor = a;
}

#[test]
fn independent_modular_reference_checks_host_and_gpu_field_products() {
    const P: u128 = u128::MAX - 0xffffa7f7 + 1;
    fn add(a: u128, b: u128) -> u128 {
        if a >= P - b {
            a - (P - b)
        } else {
            a + b
        }
    }
    fn multiply(mut a: u128, mut b: u128) -> u128 {
        let mut result = 0;
        while b != 0 {
            if b & 1 != 0 {
                result = add(result, a);
            }
            a = add(a, a);
            b >>= 1;
        }
        result
    }
    let mut seed = 0xdeadbeef112233445566778899aabbccu128;
    let mut values = vec![0, 1, P - 1, P - 2, 1 << 127, u64::MAX as u128];
    for _ in 0..500 {
        seed ^= seed << 23;
        seed ^= seed >> 19;
        seed ^= seed << 7;
        values.push(seed % P);
    }
    for pair in values.windows(2) {
        assert_eq!(
            (F::from_u128(pair[0]) * F::from_u128(pair[1])).to_canonical_u128(),
            multiply(pair[0], pair[1])
        );
    }
    let gpu = Gpu::new().unwrap();
    let mut p = gpu.program().unwrap();
    let x = p
        .fields(&values.iter().map(|&v| F::from_u128(v)).collect::<Vec<_>>())
        .unwrap();
    let zero = p.fields(&vec![F::zero(); values.len()]).unwrap();
    let coefficient = P - 12345;
    let coefficients = p.fields(&[F::from_u128(coefficient), F::zero()]).unwrap();
    let y = p.linear(x, zero, coefficients).unwrap();
    let got = p.execute(&[y]).unwrap();
    for (&expected, w) in values.iter().zip(got.outputs[0].as_chunks::<4>().0.iter()) {
        let actual =
            w[0] as u128 | ((w[1] as u128) << 32) | ((w[2] as u128) << 64) | ((w[3] as u128) << 96);
        assert!(actual < P);
        assert_eq!(actual, multiply(expected, coefficient));
    }
}
