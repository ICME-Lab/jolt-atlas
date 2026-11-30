use super::Metal;

#[test]
fn signed_rounding_digits_match_ties_and_neighbors() {
    let gpu = Metal::new().unwrap();
    let x: Vec<i32> = (0..2048)
        .map(|i| [1, -1, 6, -6][i / 1024 * 2 + i % 2])
        .collect();
    let w: Vec<i32> = (0..1024).map(|i| i as i32 / 2 % 65 - 32).collect();
    let input = gpu.upload(&x).unwrap();
    let weights = gpu.upload(&w).unwrap();
    let output = gpu.buffer(2048 * 4, false).unwrap();
    let error = gpu.upload(&[0u32]).unwrap();
    let digits = gpu.buffer(2048 * 80, false).unwrap();
    let records = gpu.buffer(2 * 35 * 16, false).unwrap();
    let sums = gpu.buffer(16, false).unwrap();
    let middle = gpu.buffer(2048 * 37, false).unwrap();
    let archive = gpu.buffer(2 * 2056 * 4, true).unwrap();
    let packed = gpu.buffer(47 * 4096, false).unwrap();
    let slots = gpu.upload(&[1u32, 0]).unwrap();
    gpu.submit(|e| unsafe {
        for (mode, columns) in [(1, &digits), (2, &middle), (3, &archive)] {
            gpu.dispatch(
                e,
                18,
                &[
                    (&input, 0),
                    (&weights, 0),
                    (&output, 0),
                    (&error, 0),
                    (columns, 0),
                    (&records, 0),
                    (&sums, 0),
                    (&slots, 0),
                ],
                [1024u32, mode, 2],
                2,
            );
        }
        gpu.dispatch(
            e,
            201,
            &[(&archive, 0), (&packed, 0), (&error, 0)],
            [0u32, 2, 0],
            47 * 32,
        );
        Ok(())
    })
    .unwrap();
    unsafe {
        assert_eq!(Metal::contents::<u32>(&error).read(), 0);
        assert_eq!(Metal::contents::<[u64; 2]>(&sums).read(), [1024, 36 * 1024]);
        for i in 0..2048 {
            let d = [16, 17][i / 1024];
            let n = x[i] * w[i % 1024];
            let q = n.signum() * ((n.abs() + d / 2) / d);
            assert_eq!(*Metal::contents::<i32>(&output).add(i), q);
            let dst = (i ^ 1024) * 37;
            let witness = std::slice::from_raw_parts(Metal::contents::<u8>(&middle).add(dst), 37);
            let limb = |lo: usize, hi: usize| {
                witness[lo..hi]
                    .iter()
                    .rev()
                    .fold(0i64, |v, &k| v * 16 + i64::from(k))
            };
            let pos = i64::from(q > 0);
            let neg = i64::from(q < 0);
            let half = i64::from((d - 1) / 2);
            let even = i64::from(d % 2 == 0);
            let rem = i64::from(n - q * d);
            assert_eq!(
                &witness[34..],
                &[pos as u8, neg as u8, (1 - pos - neg) as u8]
            );
            assert_eq!(limb(0, 7), i64::from(q) - pos + 0xfffffff * neg);
            assert_eq!(limb(7, 14), 0xfffffff * pos - neg - i64::from(q));
            assert_eq!(limb(14, 24), half + rem + even * pos);
            assert_eq!(limb(24, 34), half - rem + even * neg);
            let expected = [
                limb(0, 7),
                limb(7, 14),
                i64::from(d) - 1 + 2 * rem + pos,
                i64::from(d) - 1 - 2 * rem + neg,
                pos,
                neg,
                1 - pos - neg,
            ];
            let columns = Metal::contents::<u8>(&packed);
            for (j, value) in expected.into_iter().enumerate() {
                let first = if j < 4 { 2 * j } else { j + 4 };
                for nibble in 0..if j < 4 { 8 } else { 4 } {
                    let index = (i / 1024 * 11 + first + nibble / 4) * 4096
                        + (nibble % 4) * 1024
                        + i % 1024;
                    assert_eq!(i64::from(*columns.add(index)), (value >> (4 * nibble)) & 15);
                }
            }
            let bytes = std::slice::from_raw_parts(Metal::contents::<u8>(&digits).add(80 * i), 30);
            assert!(bytes.iter().all(|&v| v < 16));
            let decode = |start: usize| {
                bytes[start..start + 7]
                    .iter()
                    .rev()
                    .fold(0i32, |a, &b| a * 16 + i32::from(b))
            };
            let sign = i32::from(bytes[28]);
            assert_eq!(sign + i32::from(bytes[29]), 1);
            assert_eq!(decode(0) - sign * 0xfffffff, x[i]);
            let neg = sign ^ i32::from(w[i % 1024] < 0);
            assert_eq!(decode(7) - neg * 0xfffffff, q);
            assert_eq!(decode(14) + decode(21), d - 1);
            assert_eq!(decode(14) - d / 2 + (1 - d % 2) * neg, n - q * d);
        }
    }
}

#[test]
fn down_projection_encodes_both_halfway_boundaries() {
    let gpu = Metal::new().unwrap();
    let cases = [
        -24577i32, -24576, -24575, -8193, -8192, -8191, 0, 8191, 8192, 8193, 24575, 24576, 24577,
    ];
    let mut quotients = Vec::new();
    let mut rem = Vec::new();
    for raw in cases.into_iter().cycle().take(1024) {
        let q = raw.signum() * ((raw.abs() + 8192) / 16384);
        quotients.push(q);
        rem.push(raw - 16384 * q);
    }
    let residual = gpu.upload(&quotients).unwrap();
    let skip = gpu.upload(&[0i32; 1024]).unwrap();
    let remainders = gpu.upload(&rem).unwrap();
    let positions = gpu.upload(&[0u32]).unwrap();
    let archive = gpu.buffer(2049 * 4, false).unwrap();
    let digits = gpu.buffer(1024 * 80, false).unwrap();
    gpu.submit(|e| unsafe {
        gpu.dispatch(e, 204, &[(&residual, 0), (&remainders, 0), (&archive, 0)], 0u32, 8);
        gpu.dispatch(
            e,
            78,
            &[
                (&residual, 0),
                (&skip, 0),
                (&remainders, 0),
                (&positions, 0),
                (&digits, 0),
            ],
            30u32,
            8,
        );
        Ok(())
    })
    .unwrap();
    let archived = unsafe { std::slice::from_raw_parts(Metal::contents::<i32>(&archive), 2049) };
    assert_eq!(archived[0], 16384);
    for i in 0..1024 {
        assert_eq!(archived[1+2*i..3+2*i], [quotients[i], rem[i]]);
        let d = unsafe {
            std::slice::from_raw_parts(Metal::contents::<u8>(&digits).add(80 * i + 30), 25)
        };
        let value = |lo: usize, hi: usize| {
            d[lo..hi]
                .iter()
                .rev()
                .fold(0i32, |s, &v| s * 16 + i32::from(v))
        };
        let (p, n, z) = (i32::from(d[22]), i32::from(d[23]), i32::from(d[24]));
        assert_eq!(p + n + z, 1);
        assert_eq!(value(0, 7) + p - 0xfffffff * n, quotients[i]);
        assert_eq!(value(0, 7) + value(7, 14), 0xffffffe * (p + n));
        assert_eq!(value(14, 18) - 8191 - p, rem[i]);
        assert_eq!(value(14, 18) + value(18, 22), 16382 + p + n);
    }
}

#[test]
fn silu_interval_digits_cover_signed_ties_and_both_tails() {
    let gpu = Metal::new().unwrap();
    let bound = 0x0fff_ffffi32;
    let cases = [
        -bound, -262177, -262176, -262175, -97, -96, -95, -33, -32, -31, 0, 31, 32, 33, 95, 96, 97,
        262175, 262176, 262177, bound,
    ];
    let x: Vec<_> = cases.into_iter().cycle().take(3072).collect();
    let gate = gpu.upload(&x).unwrap();
    let zero = gpu.upload(&[0i32; 3072]).unwrap();
    let lut = gpu.upload(&[0i32; 8193]).unwrap();
    let pos = gpu.upload(&[0u32]).unwrap();
    let out = gpu.buffer(3072 * 82, false).unwrap();
    gpu.submit(|e| unsafe {
        gpu.dispatch(
            e,
            82,
            &[
                (&zero, 0),
                (&zero, 0),
                (&pos, 0),
                (&out, 0),
                (&gate, 0),
                (&lut, 0),
            ],
            1u32,
            24,
        );
        Ok(())
    })
    .unwrap();
    let mask = gpu.upload(&[0u64]).unwrap();
    let captured = gpu.buffer(x.len() * 4, true).unwrap();
    let packed = gpu.buffer(47 * 4096, false).unwrap();
    gpu.submit(|e| unsafe {
        gpu.dispatch(e, 189, &[(&gate, 0), (&captured, 0), (&mask, 0)], 0u32, 24);
        gpu.dispatch(
            e,
            190,
            &[(&captured, 0), (&packed, 0), (&mask, 0)],
            [0u32, 1, 1],
            47 * 32,
        );
        Ok(())
    })
    .unwrap();
    let mask = unsafe { Metal::contents::<u64>(&mask).read() };
    let columns = unsafe { std::slice::from_raw_parts(Metal::contents::<u8>(&packed), 47 * 4096) };
    let planes: Vec<_> = (0..28).filter(|b| mask >> b & 1 != 0).collect();
    assert!(columns[4096 * planes.len()..].iter().all(|&d| d == 16));
    let digits = unsafe { std::slice::from_raw_parts(Metal::contents::<u8>(&out), 3072 * 82) };
    let decode = |at: usize, n: usize| {
        digits[at..at + n]
            .iter()
            .rev()
            .fold(0i32, |a, &b| a * 16 + i32::from(b))
    };
    for (j, &x) in x.iter().enumerate() {
        let t = x.signum() * ((x.abs() + 32) / 64);
        let (lo, hi, key) = if t < -4096 {
            (-bound, -262176, 8193)
        } else if t > 4096 {
            (262176, bound, 8194)
        } else {
            (
                64 * t - 32 + i32::from(t <= 0),
                64 * t + 32 - i32::from(t >= 0),
                4096 + t,
            )
        };
        assert_eq!(decode(3072 * 78 + 4 * j, 4), key);
        let delta = [x - lo, hi - x];
        let want = if key == 8194 {
            [0, 0, delta[0], delta[1]]
        } else {
            [delta[0], delta[1], 0, 0]
        };
        let mut from_columns = [0i32; 4];
        for (col, &plane) in planes.iter().enumerate() {
            let digit = columns[col * 4096 + j];
            assert!(digit < 16);
            from_columns[plane / 7] += i32::from(digit) << (4 * (plane % 7));
        }
        assert_eq!(from_columns, want);
        for (n, v) in want.into_iter().enumerate() {
            assert_eq!(decode(3072 * 50 + 28 * j + n * 7, 7), v);
        }
    }
}

#[test]
fn attention_division_encodes_both_signs_and_odd_masses() {
    let gpu = Metal::new().unwrap();
    let mut scores = vec![0i32; 2 * 16 * 2];
    let mut v = vec![0i32; 2 * 1024];
    let mut context = vec![0i32; 2 * 2048];
    for h in 0..16 {
        let mass = 2 + (h % 2) as i32;
        scores[(16 + h) * 2] = 1;
        scores[(16 + h) * 2 + 1] = mass - 1;
        for c in 0..128 {
            let raw = (c as i32 % 17) - 8;
            v[(h / 2) * 128 + c] = raw;
            context[(16 + h) * 128 + c] = raw.signum() * ((raw.abs() + mass / 2) / mass);
        }
    }
    let weights = gpu.upload(&scores).unwrap();
    let values = gpu.upload(&v).unwrap();
    let quotients = gpu.upload(&context).unwrap();
    let positions = gpu.upload(&[1u32]).unwrap();
    let digits = gpu.buffer(2048 * 37, false).unwrap();
    gpu.submit(|e| unsafe {
        gpu.dispatch(
            e,
            110,
            &[
                (&weights, 0),
                (&values, 0),
                (&quotients, 0),
                (&positions, 0),
                (&digits, 0),
            ],
            2u32,
            16,
        );
        Ok(())
    })
    .unwrap();
    let data = unsafe { std::slice::from_raw_parts(Metal::contents::<u8>(&digits), 2048 * 37) };
    for (i, row) in data.chunks_exact(37).enumerate() {
        let decode = |a: usize, b: usize| {
            row[a..b]
                .iter()
                .rev()
                .fold(0i64, |x, &d| 16 * x + i64::from(d))
        };
        let (p, n, z) = (row[34] as i64, row[35] as i64, row[36] as i64);
        let m = 2 + (i / 128 % 2) as i64;
        let raw = (i % 128 % 17) as i64 - 8;
        let q = i64::from(context[2048 + i]);
        assert_eq!(p + n + z, 1);
        assert_eq!(decode(0, 7) + p - 0xfffffff * n, q);
        assert_eq!(decode(0, 7) + decode(7, 14), 0xffffffe * (p + n));
        assert_eq!(decode(14, 24) - (m - 1) / 2 - (1 - m % 2) * p, raw - m * q);
        assert_eq!(
            decode(14, 24) + decode(24, 34),
            2 * ((m - 1) / 2) + (1 - m % 2) * (p + n)
        );
    }
}

#[test]
fn exponential_addresses_round_clamp_and_exclude_future_scores() {
    let gpu = Metal::new().unwrap();
    let mut scores = vec![0i32; 7 * 16 * 7];
    for head in 0..16 {
        scores[(5 * 16 + head) * 7..(5 * 16 + head + 1) * 7]
            .copy_from_slice(&[0, -31, -32, -262111, -262112, -300000, 500000]);
    }
    let scores = gpu.upload(&scores).unwrap();
    let positions = gpu.upload(&[5u32, 0]).unwrap();
    let digits = gpu.buffer(2 * 16 * 8 * 4, false).unwrap();
    let slack = gpu.buffer(2 * 16 * 8 * 16, false).unwrap();
    let records = gpu.buffer(32 * 128 * 16, false).unwrap();
    gpu.submit(|e| unsafe {
        gpu.dispatch(
            e,
            112,
            &[
                (&scores, 0),
                (&positions, 0),
                (&digits, 0),
                (&slack, 0),
                (&records, 0),
            ],
            [7u32, 8, 128],
            32,
        );
        Ok(())
    })
    .unwrap();
    let gaps = unsafe { std::slice::from_raw_parts(Metal::contents::<[u8; 16]>(&slack), 32 * 8) };
    for (i, cell) in gaps.iter().enumerate() {
        let value = |v: &[u8]| v.iter().rev().fold(0u32, |a, &b| a * 16 + u32::from(b));
        let (lo, hi) = (value(&cell[..8]), value(&cell[8..]));
        if i / 8 < 16 && i % 8 <= 5 {
            let gap = [0, 31, 32, 262111, 262112, 300000][i % 8];
            let key = ((gap + 32) / 64u32).min(4096);
            let lower = (64 * key).saturating_sub(32);
            let upper = if key == 4096 {
                2 * 0xfffffff
            } else {
                64 * key + 31
            };
            assert_eq!((lo, hi), (gap - lower, upper - gap));
        }
    }
    let rows =
        unsafe { std::slice::from_raw_parts(Metal::contents::<[u8; 4]>(&digits), 2 * 16 * 8) };
    for (i, row) in rows.chunks_exact(8).enumerate() {
        let ids: Vec<_> = row
            .iter()
            .map(|v| v.iter().rev().fold(0u32, |a, &b| 16 * a + u32::from(b)))
            .collect();
        if i < 16 {
            assert_eq!(ids, [0, 0, 1, 4095, 4096, 4096, 0, 0]);
        } else {
            assert_eq!(ids, [0; 8]);
        }
    }
}

#[test]
fn mixed_norm_rows_check_each_statistic_and_zero_padding() {
    use crate::{add, inverse, mul, norm_statistics};
    // The two live rows have integer divisors 16 and 17. The last two witness rows are zero.
    let point = [3, 5];
    let basis = crate::equality(&point);
    let a = [inverse(16), 16, 1024, 13824, 19967];
    let b = [inverse(17), 17, 36864, 15872, 19967];
    let expected = std::array::from_fn(|i| add(mul(basis[0], a[i]), mul(basis[1], b[i])));
    let check = |e| norm_statistics([1024, 36864].into_iter(), &point, 1024, e);
    assert!(check(expected));
    for i in 0..5 {
        let mut corrupt = expected;
        corrupt[i] = add(corrupt[i], 1);
        assert!(!check(corrupt));
    }
}

#[test]
fn causal_maximum_records_the_key_and_signed_dot_before_overwriting_scores() {
    let gpu = Metal::new().unwrap();
    let n = 3;
    let mut q = vec![0i32; n * 2048];
    let mut k = vec![0i32; n * 1024];
    let mut scores = vec![0i32; n * 16 * n];
    let factors = [1, -2, 1];
    for t in 0..n {
        for h in 0..16 {
            let sign = 1 - 2 * (h % 2) as i32;
            q[(t * 16 + h) * 128] = sign * 16384;
            k[(t * 8 + h / 2) * 128] = factors[t] * 16384;
            for i in 0..=t {
                scores[(t * 16 + h) * n + i] = sign * factors[i] * 1448;
            }
        }
    }
    let q = gpu.upload(&q).unwrap();
    let k = gpu.upload(&k).unwrap();
    let scores = gpu.upload(&scores).unwrap();
    let values = gpu.upload(&vec![0i32; n * 1024]).unwrap();
    let mut lut = [0u32; 4096];
    lut[0] = 1 << 24;
    let lut = gpu.upload(&lut).unwrap();
    let output = gpu.buffer(n * 2048 * 4, false).unwrap();
    let error = gpu.upload(&[0u32]).unwrap();
    let rows = gpu.buffer(n * 32 * 8, false).unwrap();
    gpu.submit(|e| unsafe {
        gpu.dispatch(
            e,
            22,
            &[
                (&scores, 0),
                (&values, 0),
                (&lut, 0),
                (&output, 0),
                (&error, 0),
                (&output, 0),
                (&output, 0),
                (&output, 0),
                (&rows, 0),
                (&q, 0),
                (&k, 0), (&output,0),
            ],
            [n as u32, 0, n as u32, 0],
            n * 16,
        );
        Ok(())
    })
    .unwrap();
    let words = unsafe { std::slice::from_raw_parts(Metal::contents::<u64>(&rows), 32 * n) };
    for t in 0..n {
        for h in 0..16 {
            let g = t * 16 + h;
            let expected = usize::from(t > 0 && h % 2 == 1);
            let index = (words[g] >> 48) as u32;
            assert_eq!(index as usize, expected);
            let sign = 1 - 2 * (h % 2) as i64;
            assert_eq!(
                words[16 * n + g] as i64,
                sign * i64::from(factors[expected]) * (1 << 28)
            );
            assert_eq!(
                words[g] & ((1u64 << 48) - 1),
                if t == 2 && h % 2 == 0 {
                    2 << 24
                } else {
                    1 << 24
                }
            );
        }
    }
}

#[test]
fn silu_group_distinguishes_live_and_padded_columns() {
    let mut record = crate::DigitOpening {
        heads: Vec::new(),
        original: [0; 47],
        rounds: [[0; 3]; 16],
        values: [0; 47],
        proof: Vec::new().into(),
    };
    let root = [0; 256];
    let point = [0; 16];
    assert!(
        record
            .onehot(&root, &point, 1, 1, None, None, false)
            .is_ok()
    );
    assert!(
        record
            .onehot(&root, &point, 0, 1, None, None, false)
            .is_err()
    );
    record.original[0] = 1;
    assert!(
        record
            .onehot(&root, &point, 1, 1, None, None, false)
            .is_err()
    );
    record.original[0] = 0;
    record.values[3] = 1;
    assert!(
        record
            .onehot(&root, &point, 1, 1, None, None, false)
            .is_err()
    );
}

#[test]
fn attention_lookup_queries_stop_inside_the_shared_tile() {
    let gpu = Metal::new().unwrap();
    let columns = gpu.upload(&vec![0u8; 47 * 4096]).unwrap();
    let point = gpu.upload(&[0u128; 16]).unwrap();
    let rows = gpu.upload(&[1u128; 4096]).unwrap();
    let out = gpu.buffer(47 * 16, false).unwrap();
    // Four digit columns share each tile. Group 1 starts at column 47,
    // the final column of tile 11. Tile 12 is only partly in the query.
    for limit in [12 * 4096, 12 * 4096 + 768, 13 * 4096] {
        gpu.submit(|e| unsafe {
            gpu.dispatch(
                e,
                192,
                &[(&columns, 0), (&point, 0), (&rows, 0), (&out, 0)],
                [47u32, 2, 4, limit],
                47,
            );
            Ok(())
        })
        .unwrap();
        let values = unsafe { Metal::contents::<[u128; 47]>(&out).read() };
        for (i, value) in values.into_iter().enumerate() {
            let start = (47 + i as u32) / 4 * 4096;
            assert_eq!(value, u128::from(limit.saturating_sub(start).min(4096)));
        }
    }
}

#[test]
fn qk_digits_preserve_signed_ties_and_wide_first_quotients() {
    let gpu = Metal::new().unwrap();
    let dot = [
        0i64,
        8192,
        -8192,
        16384 * 1024 - 8192,
        -16384 * 1024 + 8192,
        16384 * 2_500_000_000,
        -16384 * 2_500_000_000,
    ];
    let n = dot.len();
    let nearest = |v: i64| v.signum() * ((v.abs() + 8192) / 16384);
    let mut scores = vec![0i32; n * n * 16];
    let mut rem = vec![[0i16; 2]; n * 16];
    let mut expected = vec![];
    for h in 0..16 {
        for (k, &raw) in dot.iter().enumerate() {
            let a = nearest(raw);
            let b = nearest(a * 1448);
            let r1 = raw - 16384 * a;
            let r2 = 1448 * a - 16384 * b;
            scores[((n - 1) * 16 + h) * n + k] = b as i32;
            rem[h * n + k] = [r1 as i16, r2 as i16];
            for (q, r, l) in [(a, r1, 8), (b, r2, 7)] {
                let (p, n) = (i64::from(q > 0), i64::from(q < 0));
                let bound = (1i64 << (4 * l)) - 1;
                for (x, len) in [
                    (q - p + bound * n, l),
                    (bound * p - n - q, l),
                    (8191 + r + p, 4),
                    (8191 - r + n, 4),
                ] {
                    assert!((0..1i64 << (4 * len)).contains(&x));
                    for j in 0..len {
                        expected.push(((x >> (4 * j)) & 15) as u8);
                    }
                }
                expected.extend([p as u8, n as u8, (1 - p - n) as u8]);
            }
        }
    }
    let (scores, pos, slots, rem) = (
        gpu.upload(&scores).unwrap(),
        gpu.upload(&[(n - 1) as u32]).unwrap(),
        gpu.upload(&vec![0u32; n]).unwrap(),
        gpu.upload(&rem).unwrap(),
    );
    let out = gpu.buffer(expected.len(), false).unwrap();
    gpu.submit(|e| unsafe {
        gpu.dispatch(
            e,
            200,
            &[(&scores, 0), (&pos, 0), (&slots, 0), (&rem, 0), (&out, 0)],
            [n as u32; 2],
            16,
        );
        Ok(())
    })
    .unwrap();
    assert_eq!(
        unsafe { std::slice::from_raw_parts(Metal::contents::<u8>(&out), expected.len()) },
        expected
    );
}

#[test]
fn head_evaluations_authenticate_at_one_akita_point() {
    use crate::{add, mul, hash, inverse};
    let gpu=Metal::new().unwrap();
    let point:[u128;16]=std::array::from_fn(|i|match i {4..=10=>i as u128+2,14=>mul(16,inverse(17)),15=>mul(256,inverse(257)),_=>0});
    let raw:Vec<_>=(0..47*4096).map(|j| ((j^(j/197)^(j/89))%17) as u8).collect();
    let root=[13;256];let root_gpu=gpu.upload(&root).unwrap();
    let coords=gpu.upload(&point).unwrap();let digits=gpu.upload(&raw).unwrap();
    let heads=gpu.buffer(47*8*16,false).unwrap();let query=gpu.buffer(4096*16,true).unwrap();
    let original=gpu.buffer(47*16,false).unwrap();
    let chain=gpu.upload(&hash(b"akita/rounding/heads/v1")).unwrap();
    gpu.submit(|e|unsafe{
        gpu.dispatch(e,59,&[(&coords,64),(&query,0)],[4096u32,0,0,1],32);
        gpu.dispatch(e,206,&[(&digits,0),(&query,0),(&heads,0)],0u32,47*8);
        for (buf,words) in [(&root_gpu,32u32),(&coords,32),(&heads,47*8*2)]{
            gpu.dispatch(e,44,&[(&chain,0),(buf,0),(buf,0)],[words,0],1);
        }
        gpu.dispatch(e,45,&[(&chain,0),(&coords,11*16)],3u32,1);
        gpu.dispatch(e,59,&[(&coords,64),(&query,0)],[4096u32,0,0,1],32);
        gpu.dispatch(e,192,&[(&digits,0),(&coords,0),(&query,0),(&original,0)],[0u32,1,11,0],47);
        Ok(())
    }).unwrap();
    let mut r=crate::DigitOpening{heads:unsafe{std::slice::from_raw_parts(Metal::contents::<[u128;8]>(&heads),47)}.to_vec(),
        original:unsafe{Metal::contents::<[u128;47]>(&original).read()},rounds:[[0;3];16],values:[0;47],proof:Vec::new().into()};
    let mut check=point;r.bind_heads(&root,&mut check).unwrap();
    assert_eq!(check,unsafe{Metal::contents::<[u128;16]>(&coords).read()});
    r.heads[7][3]=add(r.heads[7][3],1);
    assert!(r.bind_heads(&root,&mut {point}).is_err());
}

#[test]
fn attention_division_columns_preserve_wide_remainders_and_per_head_masses() {
    let gpu = Metal::new().unwrap();
    let mut archive = vec![0i32; 2*4112];
    let fields = |row:usize,c:usize| {
        let den = (1i64<<37) + 769i64*(1+(c/128) as i64) + row as i64;
        let q = (c%3) as i64 - 1;
        let r = ((den-3)/2) * if q<0 {-1} else {1};
        (q,r,den)
    };
    for (row, dst) in archive.chunks_exact_mut(4112).enumerate() {
        for c in 0..1024 {
            let (q,r,d)=fields(row,c);
            dst[c]=q as i32;
            dst[1024+2*c]=r as i32; dst[1025+2*c]=(r>>32) as i32;
            dst[3072+2*(c/128)]=d as i32;dst[3073+2*(c/128)]=(d>>32) as i32;
        }
    }
    let a=gpu.upload(&archive).unwrap();
    let out=gpu.buffer(47*4096,false).unwrap();
    gpu.submit(|e| unsafe {gpu.dispatch(e,201,&[(&a,0),(&out,0),(&a,0)],[0u32,2,3],47*32);Ok(())}).unwrap();
    let out=unsafe{std::slice::from_raw_parts(Metal::contents::<u8>(&out),47*4096)};
    for row in 0..2 {for c in 0..1024 {
        let (q,r,d)=fields(row,c);let p=i64::from(q>0);let n=i64::from(q<0);
        let expected=[q-p+0xfffffff*n,0xfffffff*p-n-q,2*r+d-1+p,d-1-2*r+n,p,n,1-p-n];
        let mut col=13*row;
        for (want,limbs) in expected.into_iter().zip([2,2,3,3,1,1,1]) {
            let mut got=0u64;
            for l in 0..limbs {for k in 0..4 {
                got |= u64::from(out[(col+l)*4096+k*1024+c]) << (16*l+4*k);
            }}
            assert_eq!(got,want as u64);col+=limbs;
        }
    }}
    assert!(out[26*4096..].iter().all(|&d|d==16));
}

#[test]
fn device_limits_reject_impossible_allocations() {
    let gpu = Metal::new().unwrap();
    assert!(gpu.max_buffer > 0 && gpu.working_set > 0);
    assert!(gpu.buffer(gpu.max_buffer + 1, true).err().unwrap().contains("device limit"));
    assert!(gpu.admit(gpu.working_set + 1).unwrap_err().contains("working set"));
}
