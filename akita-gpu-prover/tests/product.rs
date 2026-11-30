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
