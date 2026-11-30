#![cfg(target_os = "macos")]
use akita_gpu_prover::{Metal, MODULUS};

#[test]
fn parallel_and_single_group_rounds_share_one_transcript() {
    let a: Vec<_> = (0..4096u128).map(|i| MODULUS - 1 - i * i).collect();
    let b: Vec<_> = (0..4096u128).map(|i| i.pow(5) + 1).collect();
    let gpu = Metal::new().unwrap();
    let proof = gpu
        .product(&a, &b, std::array::from_fn(|i| i as u8))
        .unwrap();
    assert_eq!(proof.rounds.len(), 12);
    // Independently computed with Python integers and hashlib.sha3_256.
    assert_eq!(
        proof.digest,
        [
            133, 29, 119, 148, 89, 239, 9, 252, 214, 108, 71, 154, 238, 171, 104, 93, 71, 234, 237,
            200, 101, 3, 218, 232, 55, 167, 104, 151, 105, 73, 175, 49
        ]
    );
    assert_eq!(
        proof.evaluations,
        [
            61632421542490769904400860127429122230,
            166691676083745734865265532182063817050
        ]
    );
}

#[test]
fn projection_returns_input_claim_and_rejects_changed_statement() {
    let gpu = Metal::new().unwrap();
    let x = [-2, 4, i32::MIN, 7, 3, 6, 2, 0];
    let w = [1, -2, 0, 2, -3, 4, 0, 1];
    // At token coordinate 2 and output coordinate 3 the two vectors
    // evaluate to [8,8,2147483652,-7] and [-11,16,0,-1].
    let claim = 47;
    let proof = gpu
        .projection(4, &x, &w, &[2], &[3], [0; 32], claim)
        .unwrap();
    let (point, _) = proof
        .verify_projection(4, &w, &[2], &[3], [0; 32], claim)
        .unwrap();
    assert_eq!(point.len(), 3);
    assert!(proof
        .verify_projection(4, &w, &[2], &[3], [0; 32], claim + 1)
        .is_err());
    let mut other = w;
    other[0] += 1;
    assert!(proof
        .verify_projection(4, &other, &[2], &[3], [0; 32], claim)
        .is_err());
}

#[test]
#[ignore = "requires QWEN3_PROJECTION"]
fn actual_qwen3_query_projection() {
    let data = std::fs::read(std::env::var_os("QWEN3_PROJECTION").unwrap()).unwrap();
    let (x, w) = data.split_at(8 * 1024 * 4);
    let x: Vec<_> = x
        .chunks_exact(4)
        .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let w: Vec<_> = w
        .chunks_exact(2)
        .map(|v| i16::from_le_bytes(v.try_into().unwrap()))
        .collect();
    // At coordinates (2,...,2), each one-bit has weight 2 and each zero-bit -1.
    let basis = |i: usize, bits: u32| -> i128 {
        (1i128 << i.count_ones())
            * if (bits - i.count_ones()) % 2 == 0 {
                1
            } else {
                -1
            }
    };
    let project = |rows: usize, entry: &dyn Fn(usize) -> i128| -> Vec<i128> {
        let mut out = vec![0; 1024];
        for row in 0..rows {
            let weight = basis(row, rows.ilog2());
            for (c, v) in out.iter_mut().enumerate() {
                *v += weight * entry(row * 1024 + c)
            }
        }
        out
    };
    let inputs = project(8, &|i| i128::from(x[i]));
    let weights = project(2048, &|i| i128::from(w[i]));
    let raw: i128 = inputs.iter().zip(weights).map(|(a, b)| a * b).sum();
    let field = |n: i128| {
        if n < 0 {
            MODULUS - n.unsigned_abs()
        } else {
            n as u128
        }
    };
    let claim = field(raw);
    let p = [2; 3];
    let q = [2; 11];
    let gpu = Metal::new().unwrap();
    let mut ms = Vec::new();
    for _ in 0..6 {
        let proof = gpu
            .projection(1024, &x, &w, &p, &q, [23; 32], claim)
            .unwrap();
        ms.push(proof.gpu_seconds * 1000.);
        let (point, value) = proof
            .verify_projection(1024, &w, &p, &q, [23; 32], claim)
            .unwrap();
        use akita_config::proof_optimized::fp128::Field;
        let f = |v| unsafe { Field::from_canonical_u128(v) };
        let mut folded: Vec<_> = inputs.iter().map(|&n| f(field(n))).collect();
        for &r in &point[3..] {
            let h = folded.len() / 2;
            for i in 0..h {
                folded[i] = folded[i] + f(r) * (folded[i + h] - folded[i]);
            }
            folded.truncate(h);
        }
        assert_eq!(f(value), folded[0]);
    }
    ms[1..].sort_by(f64::total_cmp);
    eprintln!(
        "Qwen3 layer 0 raw query projection, GPU median {:.3} ms",
        ms[3]
    );
}

#[test]
#[ignore = "requires QWEN3_CHECKPOINT"]
fn checkpoint_trace() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let gpu = Metal::new().unwrap();
    let path = std::env::var_os("QWEN3_CHECKPOINT").unwrap();
    let model = akita_gpu_prover::Qwen3::load(&gpu, path.as_ref()).unwrap();
    let ids = [
        151644, 8948, 198, 2610, 525, 264, 11190, 18328, 13, 151645, 198, 151644, 872, 198, 3923,
        279, 3410, 4723, 304, 279, 21437, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668,
        271, 32,
    ];
    let start = std::time::Instant::now();
    let trace = model.trace(&ids, &[7, 31]).unwrap();
    eprintln!(
        "32-token Qwen3 trace wall {:?}, GPU {:.3} ms",
        start.elapsed(),
        trace.gpu_seconds * 1000.
    );
    assert_eq!(trace.selected, [198, 3974]);
    let mut hash = Command::new("openssl")
        .args(["dgst", "-sha3-256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut writer = hash.stdin.take().unwrap();
    for l in 0..=28 {
        let bytes = trace
            .residual(l)
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        writer.write_all(&bytes).unwrap();
    }
    drop(writer);
    let output = hash.wait_with_output().unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8(output.stdout)
        .unwrap()
        .contains("30e1343d2b7744f9710b12b58e78411edcaa527553042f5c3e2555bf4bdd0616"));
    let key = gpu.prepare_akita_root(16, 47, [19; 32]).unwrap();
    let (cert, groups) = model.trace_and_commit(&ids[..8], &[7], &key).unwrap();
    assert_eq!(cert.selected, [198]);
    assert_eq!(cert.scores, [250973]);
    assert_eq!(groups.len(), 9);
    let mut h = Command::new("openssl")
        .args(["dgst", "-sha3-256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = h.stdin.take().unwrap();
    for g in groups {
        let prep = g.prepare_opening(&[2; 16], b"greedy").unwrap();
        for v in prep.values {
            pipe.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    drop(pipe);
    let digest = h.wait_with_output().unwrap();
    assert!(digest.status.success());
    // NumPy Q14 reference: project every token in the vocabulary, compute the
    // integer distances independently, then evaluate all 423 one-hot polynomials.
    assert!(String::from_utf8(digest.stdout)
        .unwrap()
        .contains("3b320c16a7672f5a8436d2cf2f069667ac30d8a4e5ebaf3e7d9d888b0b2a59a4"));
    if let Some(path) = std::env::var_os("QWEN3_TOKENS") {
        let text = std::fs::read_to_string(path).unwrap();
        let tokens = text
            .split_whitespace()
            .map(|t| t.parse::<u32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(tokens.len(), 1024);
        let start = std::time::Instant::now();
        let (trace, groups) = model.trace_and_commit(&tokens, &[1023], &key).unwrap();
        assert_eq!(groups.len(), 9);
        eprintln!(
            "1024-token trace + greedy commitments wall {:?}, GPU {:.3} ms, token {:?}",
            start.elapsed(),
            trace.gpu_seconds * 1000.,
            trace.selected
        );
    }
}
