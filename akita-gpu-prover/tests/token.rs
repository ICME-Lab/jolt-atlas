use super::*;
#[test]
fn full_prefix_products() {
    let metal = Metal::new().unwrap();
    for bits in [1, 3, 10, 11] {
        let n = 1 << bits;
        let mut seed = 19281298u128;
        let mut field = || {
            seed ^= seed << 23;
            seed ^= seed >> 33;
            seed ^= seed << 11;
            seed % MODULUS
        };
        let maps = (0..4 * n).map(|_| field()).collect::<Vec<_>>();
        let p = (0..bits).map(|_| field()).collect::<Vec<_>>();
        let c = [MODULUS - 1, field()];
        let evaluate = |values: &[u128], point: &[u128]| {
            let mut work = values.to_vec();
            for &r in point {
                let half = work.len() / 2;
                for i in 0..half {
                    work[i] = add(work[i], mul(r, sub(work[half + i], work[i])))
                }
                work.truncate(half);
            }
            work[0]
        };
        let v = (0..n)
            .map(|i| {
                add(
                    mul(c[0], mul(maps[i], maps[n + i])),
                    mul(c[1], mul(maps[2 * n + i], maps[3 * n + i])),
                )
            })
            .collect::<Vec<_>>();
        let s = TokenStatement {
            transcript: [7; 32],
            point: &p,
            coefficients: &c,
            value: evaluate(&v, &p),
        };
        let start = std::time::Instant::now();
        let mut proof = metal.reduce_tokens(&s, &maps).unwrap();
        let elapsed = start.elapsed();
        let r = proof.verify(&s).unwrap();
        for (map, end) in maps.chunks_exact(n).zip(&proof.evaluations) {
            assert_eq!(evaluate(map, &r), *end)
        }
        proof.rounds[0][2] = add(proof.rounds[0][2], 1);
        assert!(proof.verify(&s).is_err());
        eprintln!("{n} token positions, two products, Metal prove {elapsed:?}");
    }
}

fn projection_reference(input: &[i32], width: usize, w: &[i16], tokens: &[u128], outputs: &[u128]) {
    let mut value = 0;
    let output_weights = weights(outputs);
    for (x, t) in input.chunks_exact(width).zip(weights(tokens)) {
        let mut row = 0;
        for (k, o) in w.chunks_exact(width).zip(&output_weights) {
            let dot: i64 = k
                .iter()
                .zip(x)
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum();
            let term = mul(*o, u128::from(dot.unsigned_abs()));
            row = if dot < 0 {
                sub(row, term)
            } else {
                add(row, term)
            };
        }
        value = add(value, mul(t, row));
    }
    let s = Projection {
        transcript: [34; 32],
        tokens,
        outputs,
        rows: input.len() / width,
        width,
        weights: w,
        value,
    };
    let metal = Metal::new().unwrap();
    let start = std::time::Instant::now();
    let proof = metal.reduce_projection(&s, input).unwrap();
    let prove = start.elapsed();
    let start = std::time::Instant::now();
    let (r, claimed) = proof.verify_projection(&s).unwrap();
    let verify = start.elapsed();
    let channel = weights(&r);
    let mut expected = 0;
    for (x, t) in input.chunks_exact(width).zip(weights(tokens)) {
        let mut row = 0;
        for (&v, &c) in x.iter().zip(&channel) {
            let term = mul(c, u128::from(v.unsigned_abs()));
            row = if v < 0 {
                sub(row, term)
            } else {
                add(row, term)
            };
        }
        expected = add(expected, mul(t, row));
    }
    assert_eq!(expected, claimed);
    assert!(proof
        .verify_projection(&Projection {
            value: add(value, 1),
            ..s
        })
        .is_err());
    eprintln!("{} actual rows x {} channels x {} outputs: GPU reduction {prove:?}, public weight verification {verify:?}",s.rows,width,w.len()/width);
}
#[test]
fn padded_projection() {
    projection_reference(
        &[1, -23, 0, 4, 5, 6, -7, 8, 9],
        3,
        &[1, 3, 4, -2, 0, 3, 1, 17, -6],
        &[345, MODULUS - 17],
        &[5, 17],
    );
}
#[test]
#[ignore = "requires QWEN3_PROJECTION fixture: eight Q14 embedding rows (i32), then layer zero Q14 q_proj weights (i16)"]
fn checkpoint_projection() {
    let b = std::fs::read(std::env::var_os("QWEN3_PROJECTION").unwrap()).unwrap();
    let (x, w) = b.split_at(8 * 1024 * 4);
    assert_eq!(w.len(), 2048 * 1024 * 2);
    let x = x
        .chunks_exact(4)
        .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
        .collect::<Vec<_>>();
    let w = w
        .chunks_exact(2)
        .map(|v| i16::from_le_bytes(v.try_into().unwrap()))
        .collect::<Vec<_>>();
    projection_reference(&x, 1024, &w, &[7, 9, 23], &(17..28).collect::<Vec<_>>());
}

#[test]
#[ignore = "requires QWEN3_CHECKPOINT"]
fn qwen_trace() {
    let path = std::env::var_os("QWEN3_CHECKPOINT").unwrap();
    let gpu = Metal::new().unwrap();
    let start = std::time::Instant::now();
    let model = Qwen3::load(&gpu, path.as_ref()).unwrap();
    let load = start.elapsed();
    let tokens = [
        151644, 8948, 198, 2610, 525, 264, 11190, 18328, 13, 151645, 198, 151644, 872, 198, 3923,
        279, 3410, 4723, 304, 279, 21437, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668,
        271, 32,
    ];
    let start = std::time::Instant::now();
    let trace = model.trace(&tokens, &[7, 31]).unwrap();
    eprintln!(
        "real Qwen3 weight load {load:?}, 32-token full trace {:?}",
        start.elapsed()
    );
    assert_eq!(trace.selected, [198, 3974]);
    let key = gpu.prepare_akita_root(16, 47, [17; 32]).unwrap();
    let start = std::time::Instant::now();
    let witness = model.commit_greedy(&trace, 1, &key).unwrap();
    let commit = start.elapsed();
    let st = witness.statement([9; 32]).unwrap();
    let head = st.head();
    let vocab_point = head.vocabulary;
    eprintln!(
        "full-vocabulary greedy distance commitments {commit:?}, {} roots",
        witness.groups.len()
    );
    let start = std::time::Instant::now();
    let proof = model.reduce_head(&trace, &head).unwrap();
    let prove = start.elapsed();
    let matrix =
        unsafe { std::slice::from_raw_parts(model.embed.contents().cast::<i16>(), VOCAB * WIDTH) };
    let start = std::time::Instant::now();
    let norm_weights: Vec<_> =
        unsafe { std::slice::from_raw_parts(model.last.contents().cast::<u16>(), WIDTH) }
            .iter()
            .map(|&v| (f32::from_bits(u32::from(v) << 16) * 16384.).round() as i32)
            .collect();
    let claims = proof.verify(&head, matrix, &norm_weights).unwrap();
    let verify = start.elapsed();
    let hidden = unsafe {
        std::slice::from_raw_parts(
            trace.normalized.contents().cast::<i32>().add(31 * WIDTH),
            WIDTH,
        )
    };
    let mut check = 0;
    let residual = unsafe {
        std::slice::from_raw_parts(
            trace.residuals[LAYERS]
                .contents()
                .cast::<i32>()
                .add(31 * WIDTH),
            WIDTH,
        )
    };
    assert_eq!(
        proof.norm.squares,
        residual
            .iter()
            .map(|&x| u128::from(x.unsigned_abs()).pow(2))
            .sum()
    );
    for (&v, p) in residual.iter().zip(weights(&claims.channels)) {
        let x = mul(p, u128::from(v.unsigned_abs()));
        check = if v < 0 { sub(check, x) } else { add(check, x) };
    }
    assert_eq!(check, claims.residual);
    let dots = matrix
        .chunks_exact(WIDTH)
        .map(|row| {
            row.iter()
                .zip(hidden)
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum::<i64>()
        })
        .collect::<Vec<_>>();
    let score = (dots[3974].abs() + 8192) / 16384 * dots[3974].signum();
    let mut slack = 0;
    for (i, (&dot, p)) in dots.iter().zip(weights(&vocab_point)).enumerate() {
        let bound = score - i64::from(i < 3974);
        let difference = bound * 16384 + 8192 - i64::from(bound >= 0) - dot;
        let mut decoded = 0u64;
        for d in 0..14 {
            let poly = d * 38 + i / 4096;
            let address = unsafe {
                witness.groups[poly / 47]
                    .addresses
                    .contents()
                    .add(poly % 47 * 4096 + i % 4096)
                    .read()
            };
            assert!(address < 16);
            decoded |= u64::from(address) << (4 * d);
        }
        assert_eq!(decoded, difference as u64);
        assert!(difference >= 0);
        slack = add(slack, mul(p, difference as u128));
    }
    assert_eq!(slack, claims.slack);
    let start = std::time::Instant::now();
    let (digits, mut opening) = witness.reduce_digits([9; 32], claims.slack).unwrap();
    eprintln!(
        "greedy digit sumcheck + 12 opening preparations {:?}",
        start.elapsed()
    );
    let check = |opening: &[OpeningPreparation]| {
        st.verify_digits(
            claims.slack,
            &digits,
            &opening
                .iter()
                .map(|g| g.values.as_slice())
                .collect::<Vec<_>>(),
        )
    };
    assert!(check(&opening).is_ok());
    opening[0].values[0] = add(opening[0].values[0], 1);
    assert!(check(&opening).is_err());

    eprintln!("full-vocabulary output head + final RMSNorm: prove {prove:?}, verify {verify:?}");
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut hash = Command::new("openssl")
        .args(["dgst", "-sha3-256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = hash.stdin.take().unwrap();
    for buf in trace.residuals {
        pipe.write_all(unsafe { std::slice::from_raw_parts(buf.contents(), 32 * 1024 * 4) })
            .unwrap();
    }
    drop(pipe);
    let out = hash.wait_with_output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8(out.stdout)
        .unwrap()
        .contains("30e1343d2b7744f9710b12b58e78411edcaa527553042f5c3e2555bf4bdd0616"));
    if let Some(path) = std::env::var_os("QWEN3_TOKENS") {
        let text = std::fs::read_to_string(path).unwrap();
        let ids: Vec<u32> = text
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(ids.len(), 1024);
        let start = std::time::Instant::now();
        let trace = model.trace(&ids, &[1023]).unwrap();
        eprintln!(
            "1024-token trace {:?}, last selection {:?}",
            start.elapsed(),
            trace.selected
        );
    }
}

#[test]
fn akita_public_stream_and_commitment() {
    use akita_config::proof_optimized::fp128::Field;
    use akita_types::{derive_public_matrix_prefix, AkitaSetupSeed};
    let g = Metal::new().unwrap();
    let seed = [17; 32];
    for (vars, polys) in [(13, 2), (16, 47)] {
        let start = std::time::Instant::now();
        let key = g.prepare_akita_root(vars, polys, seed).unwrap();
        let setup = start.elapsed();
        let n = (key.polynomials * key.blocks * key.degree * 43)
            .max(key.polynomials * key.blocks / key.slices * key.degree * key.ranks * 43);
        let reference =
            derive_public_matrix_prefix::<Field>(n, &AkitaSetupSeed::shake256_paged_v1(seed));
        let public = reference.as_field_slice();
        let a = unsafe { std::slice::from_raw_parts(key.key.contents().cast::<u128>(), n) };
        for (i, (&x, y)) in a.iter().zip(public).enumerate() {
            assert_eq!(x, y.to_canonical_u128(), "public coefficient {i}")
        }
        let mut addresses = vec![16; polys * (1 << (vars - 4))];
        addresses[0] = 1;
        let last = addresses.len() - 1;
        addresses[last] = 9;
        let start = std::time::Instant::now();
        let root = key.commit(&addresses).unwrap();
        let commit = start.elapsed();
        assert_ne!(root, [0; 256]);
        eprintln!("Akita ({vars},{polys}) setup {setup:?}, sparse commit {commit:?}");
    }
}
