use super::*;

#[test]
#[ignore = "requires the pinned Qwen3-0.6B BF16 checkpoint"]
fn qwen3_matches_independent_fixed_point_forward() {
    let path = std::env::var_os("QWEN3_CHECKPOINT").expect("set QWEN3_CHECKPOINT");
    let metal = Metal::new().unwrap();
    let model = Qwen3::load(&metal, std::path::Path::new(&path)).unwrap();
    let tokens = [
        151644, 8948, 198, 2610, 525, 264, 11190, 18328, 13, 151645, 198, 151644, 872, 198, 3923,
        279, 3410, 4723, 304, 279, 21437, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668,
        271, 32,
    ];
    let trace = model.trace(&tokens, &[7, 31]).unwrap();
    assert_eq!(trace.selected, [198, 3974]);
    let bytes: Vec<_> = trace
        .residuals
        .iter()
        .flat_map(|buf| buf.read().into_iter().flat_map(u32::to_le_bytes))
        .collect();
    // SHA3 of the embedding and all layer outputs from the independent
    // NumPy evaluation of the stated Q14 equations on checkpoint c1899de.
    assert_eq!(
        sha3_digest(&bytes),
        [
            0x30, 0xe1, 0x34, 0x3d, 0x2b, 0x77, 0x44, 0xf9, 0x71, 0x0b, 0x12, 0xb5, 0x8e, 0x78,
            0x41, 0x1e, 0xdc, 0xaa, 0x52, 0x75, 0x53, 0x04, 0x2f, 0x5c, 0x3e, 0x25, 0x55, 0xbf,
            0x4b, 0xdd, 0x06, 0x16,
        ]
    );
    let prefix = model.trace(&tokens[..8], &[7]).unwrap();
    assert_eq!(prefix.selected, [198]);
    for (short, long) in prefix.residuals.iter().zip(&trace.residuals) {
        assert_eq!(short.read(), long.read()[..8 * QWEN_WIDTH]);
    }
}

#[test]
#[ignore = "requires the pinned Qwen3-0.6B BF16 checkpoint"]
fn qkv_reduction_matches_the_normalized_activation() {
    let path = std::env::var_os("QWEN3_CHECKPOINT").expect("set QWEN3_CHECKPOINT");
    let path = std::path::Path::new(&path);
    let metal = Metal::new().unwrap();
    let model = Qwen3::load(&metal, path).unwrap();
    let verifier = QwenVerifier::new(path).unwrap();
    let tokens = [151644, 8948, 198, 2610, 525, 264, 11190, 18328];
    let trace = model.trace(&tokens, &[7]).unwrap();
    let session = b"qkv-real-qwen3-fixed-point";
    let point = [7, 23, 47];
    let q = [13; 11];
    let k = [29; 10];
    let v = [37; 10];
    let channels: [&[u128]; 3] = [&q, &k, &v];
    let start = Instant::now();
    let result = model
        .reduce_qkv(&trace, 0, session, &point, channels)
        .unwrap();
    let elapsed = start.elapsed();
    let statement = QkvStatement {
        layer: 0,
        session,
        tokens: &point,
        channels,
        rounded: result.rounded,
        remainder: result.remainder,
    };
    let start = Instant::now();
    let claim = verifier.verify_qkv(&statement, &result.proof).unwrap();
    let verify = start.elapsed();

    let x = trace.residuals[0].read();
    let norm = model.layers[0].attention_norm.read();
    let t = verify_eq(&point.map(VerifyField));
    let u = verify_eq(
        &claim
            .channels
            .iter()
            .copied()
            .map(VerifyField)
            .collect::<Vec<_>>(),
    );
    let mut expected = VerifyField(0);
    for (row, &tw) in x.as_chunks::<1024>().0.iter().zip(&t) {
        let sum = row
            .iter()
            .map(|&x| (x as i32 as i64).unsigned_abs().pow(2))
            .sum::<u64>();
        let den = ((sum + 512) / 1024 + 268).isqrt() as i64;
        for ((&x, &w), &uw) in row.iter().zip(&norm).zip(&u) {
            let product = (x as i32 as i64) * (w as i32 as i64);
            let y = VerifyField(((product.unsigned_abs() + den as u64 / 2) / den as u64) as u128);
            let contribution = y * tw * uw;
            if product >= 0 {
                expected += contribution;
            } else {
                expected -= contribution;
            }
        }
    }
    assert_eq!(claim.value, expected.0);
    let mut changed = statement.remainder;
    changed[0] = add(changed[0], 1);
    assert!(verifier
        .verify_qkv(
            &QkvStatement {
                remainder: changed,
                ..statement
            },
            &result.proof
        )
        .is_err());
    assert!(verifier
        .verify_qkv(&statement, &result.proof[..result.proof.len() - 1])
        .is_err());
    let seed = [57; 32];
    let root = metal.prepare_akita_root(16, 47, seed).unwrap();
    let cpu = AkitaVerifier::new(16, 47, seed).unwrap();
    let start = Instant::now();
    let remainders = model.qkv_remainders(&trace, 0).unwrap();
    assert_eq!(remainders.groups(), 1);
    assert!(remainders.commit(&root, 1).is_err());
    let commitment = remainders.commit(&root, 0).unwrap();
    let commit = start.elapsed();
    let address_point = [3, 5, 7, 11].map(VerifyField);
    let value_weights = verify_eq(&address_point);
    let row = 2791;
    let point: Vec<_> = address_point
        .into_iter()
        .map(|f| f.0)
        .chain((0..12).map(|bit| ((row >> bit) & 1) as u128))
        .collect();
    let start = Instant::now();
    let opening = commitment.prepare_opening(&point).unwrap();
    let proof = opening.fold_native(session).unwrap();
    let open = start.elapsed();
    let start = Instant::now();
    cpu.verify(
        AkitaOpening {
            session,
            commitment: &commitment.payload(),
            point: &point,
            values: &opening.values,
        },
        &proof.proof,
    )
    .unwrap();
    let verify_open = start.elapsed();

    let mut expected = Vec::new();
    for (name, width) in ["q_proj", "k_proj", "v_proj"].into_iter().zip(QKV_WIDTHS) {
        let mut weights = vec![0; width * QWEN_WIDTH];
        verifier
            .file
            .quantized(
                &format!("model.layers.0.self_attn.{name}.weight"),
                &[width, QWEN_WIDTH],
                |i, value| {
                    weights[i] = value;
                    Ok(())
                },
            )
            .unwrap();
        for tile in 0..(tokens.len() * width / REMAINDER_ROWS) {
            let i = tile * REMAINDER_ROWS + row;
            let token = i / width;
            let channel = i % width;
            let input = &x[token * QWEN_WIDTH..(token + 1) * QWEN_WIDTH];
            let sum = input
                .iter()
                .map(|&v| (v as i32 as i64).unsigned_abs().pow(2))
                .sum::<u64>();
            let den = ((sum + 512) / 1024 + 268).isqrt() as i64;
            let dot = input
                .iter()
                .zip(&norm)
                .zip(&weights[channel * QWEN_WIDTH..(channel + 1) * QWEN_WIDTH])
                .map(|((&v, &n), &w)| {
                    let p = (v as i32 as i64) * (n as i32 as i64);
                    p.signum() * ((p.abs() + den / 2) / den) * i64::from(w)
                })
                .sum::<i64>();
            let y = dot.signum() * ((dot.abs() + 8192) / 16384);
            let code = (dot - 16384 * y + 8192) as usize;
            expected.extend((0..4).map(|digit| value_weights[(code >> (4 * digit)) & 15].0));
        }
    }
    expected.resize(47, 0);
    assert_eq!(opening.values, expected);
    eprintln!(
        "QKV remainder replay and commit {commit:?}, opening {open:?}, verify {verify_open:?}, {} bytes",
        proof.proof.len()
    );
    eprintln!(
        "QKV reduction {elapsed:?}, verify {verify:?}, {} bytes",
        result.proof.len()
    );
}
