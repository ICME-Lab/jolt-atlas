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
    let digits = gpu.buffer(2048 * 55, false).unwrap();
    let records = gpu.buffer(2 * 35 * 16, false).unwrap();
    gpu.submit(|e| unsafe {
        gpu.dispatch(
            e,
            18,
            &[
                (&input, 0),
                (&weights, 0),
                (&output, 0),
                (&error, 0),
                (&digits, 0),
                (&records, 0),
            ],
            [1024u32, 1],
            2,
        );
        Ok(())
    })
    .unwrap();
    unsafe {
        assert_eq!(Metal::contents::<u32>(&error).read(), 0);
        for i in 0..2048 {
            let d = [16, 17][i / 1024];
            let n = x[i] * w[i % 1024];
            let q = n.signum() * ((n.abs() + d / 2) / d);
            assert_eq!(*Metal::contents::<i32>(&output).add(i), q);
            let bytes = std::slice::from_raw_parts(Metal::contents::<u8>(&digits).add(55 * i), 30);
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
    let digits = gpu.buffer(1024 * 55, false).unwrap();
    gpu.submit(|e| unsafe {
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
            0u32,
            8,
        );
        Ok(())
    })
    .unwrap();
    for i in 0..1024 {
        let d = unsafe {
            std::slice::from_raw_parts(Metal::contents::<u8>(&digits).add(55 * i + 30), 25)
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
