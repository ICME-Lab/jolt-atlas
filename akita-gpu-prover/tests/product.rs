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
    checkpoint(None)
}

#[test]
#[ignore = "requires QWEN3_CHECKPOINT and QWEN3_TOKENS"]
fn checkpoint_proof() {
    checkpoint(Some(std::env::var_os("QWEN3_TOKENS").unwrap()))
}

fn checkpoint(token_file: Option<std::ffi::OsString>) {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let gpu = Metal::new().unwrap();
    let path = std::env::var_os("QWEN3_CHECKPOINT").unwrap();
    let model = akita_gpu_prover::Qwen3::load(&gpu, path.as_ref()).unwrap();
    let key = gpu.prepare_akita_root(16, 47, [19; 32]).unwrap();
    // Quantize the verifier's public table independently of Metal.
    use akita_gpu_prover::LayerWeights;
    use std::{
        collections::BTreeMap,
        io::{Read, Seek, SeekFrom},
    };
    let header = Command::new("python3")
        .args([
            "-c",
            r#"import json,sys
with open(sys.argv[1],'rb') as f:
 n=int.from_bytes(f.read(8),'little');h=json.loads(f.read(n))
 for k,v in h.items():
  if k.endswith('.weight'):
   a,b=v['data_offsets']; print(k,8+n+a,(b-a)//2,len(v['shape']))"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(header.status.success());
    let mut file = std::fs::File::open(&path).unwrap();
    let mut matrices = BTreeMap::new();
    let mut vectors = BTreeMap::new();
    for line in std::str::from_utf8(&header.stdout).unwrap().lines() {
        let mut words = line.split_whitespace();
        let name = words.next().unwrap().to_string();
        let start = words.next().unwrap().parse().unwrap();
        let count: usize = words.next().unwrap().parse().unwrap();
        let vector = words.next() == Some("1");
        file.seek(SeekFrom::Start(start)).unwrap();
        let mut buf = [0u8; 65536];
        let mut large = Vec::with_capacity(if vector { 0 } else { count });
        let mut small = Vec::new();
        for pos in (0..count).step_by(buf.len() / 2) {
            let n = (count - pos).min(buf.len() / 2);
            file.read_exact(&mut buf[..2 * n]).unwrap();
            let vals = buf[..2 * n].as_chunks::<2>().0.iter().map(|&b| {
                (f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16) * 16384.).round()
            });
            if vector {
                small.extend(vals.map(|x| x as i32));
            } else {
                large.extend(vals.map(|x| x as i16));
            }
        }
        if vector {
            vectors.insert(name, small);
        } else {
            matrices.insert(name, large);
        }
    }
    let layers: [LayerWeights; 28] = std::array::from_fn(|i| {
        let name = |s: &str| format!("model.layers.{i}.{s}.weight");
        let mat = |s| matrices[&name(s)].as_slice();
        let vec = |s| vectors[&name(s)].as_slice();
        LayerWeights {
            qkv: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"].map(mat),
            head_norm: ["self_attn.q_norm", "self_attn.k_norm"].map(|s| vec(s).try_into().unwrap()),
            attention: mat("self_attn.o_proj"),
            gate: mat("mlp.gate_proj"),
            up: mat("mlp.up_proj"),
            down: mat("mlp.down_proj"),
            input_norm: vec("input_layernorm").try_into().unwrap(),
            post_norm: vec("post_attention_layernorm").try_into().unwrap(),
        }
    });
    let table = &matrices["lm_head.weight"];
    let embeddings = &matrices["model.embed_tokens.weight"];
    let norm: &[i32; 1024] = vectors["model.norm.weight"].as_slice().try_into().unwrap();
    if let Some(path) = token_file {
        let text = std::fs::read_to_string(path).unwrap();
        let tokens = text
            .split_whitespace()
            .map(|t| t.parse::<u32>().unwrap())
            .collect::<Vec<_>>();
        let n = tokens.len();
        let positions = std::env::var("QWEN3_POSITIONS").map_or_else(
            |_| vec![u32::try_from(n - 1).unwrap()],
            |s| s.split(',').map(|x| x.parse::<u32>().unwrap()).collect(),
        );
        let verifier_key = akita_gpu_prover::VerifierKey::new([19; 32]);
        let reduce = |file: &[u8], ids: &[u32], scores: &[i32]| {
            verifier_key.reduce_model_bytes(
                &table, norm, &layers, embeddings, [31; 32], &tokens, &positions, ids, scores, file,
            )
        };
        if let Some(path) = std::env::var_os("QWEN3_VERIFY_FILE") {
            let reference = model.trace(&tokens, &positions).unwrap();
            let bytes = std::fs::read(path).unwrap();
            let start = std::time::Instant::now();
            reduce(&bytes, &reference.selected, &reference.scores).unwrap();
            eprintln!("{n}-token saved proof verified in {:?}", start.elapsed());
            return;
        }
        let start = std::time::Instant::now();
        let (mut trace, groups) = model
            .trace_and_commit(&tokens, &positions, &key, [31; 32])
            .unwrap();

        eprintln!(
            "{n}-token trace, commitments and reverse model Sumchecks through all 28 blocks to the embedding table wall {:?}, GPU {:.3} ms, token {:?}",
            start.elapsed(),
            trace.gpu_seconds * 1000.,
            trace.selected
        );
        let second = std::time::Instant::now();
        let mut gpu_ms = 0.;
        let mut proofs = Vec::new();
        for (g, margin) in groups
            .iter()
            .zip(&trace.head_proof.as_ref().unwrap().margins)
        {
            let prep = g.prepare_margin_opening(b"greedy").unwrap();
            assert_eq!(prep.values.as_slice(), margin.values);
            proofs.push(prep.proof());
            gpu_ms += prep.gpu_seconds * 1000.;
        }
        eprintln!(
            "{n}-token greedy PCS complete openings: {:?}, GPU {:.3} ms, combined wall {:?}",
            second.elapsed(),
            gpu_ms,
            start.elapsed()
        );
        let roots: Vec<_> = groups.iter().map(|g| g.payload()).collect();
        let digit_timer = std::time::Instant::now();
        trace.open_lookups(&key).unwrap();
        eprintln!(
            "Lookup opening generation {:?}, {} openings",
            digit_timer.elapsed(),
            trace.head_proof.as_ref().unwrap().digit_openings.len()
        );
        let mut encoded = Vec::new();
        let head = trace.head_proof.as_ref().unwrap();
        assert!(head
            .write_to(&mut encoded, &positions, &roots, &proofs[1..])
            .is_err());
        head.write_to(&mut encoded, &positions, &roots, &proofs)
            .unwrap();
        eprintln!(
            "Qwen reduction with all lookup and greedy openings: {} bytes ({} greedy opening bytes)",
            encoded.len(),
            proofs.iter().map(Vec::len).sum::<usize>()
        );
        if let Some(path) = std::env::var_os("QWEN3_PROOF_FILE") {
            std::fs::write(path, &encoded).unwrap();
        }
        eprintln!(
            "{n}-token proof generation including serialization and requested file write {:?}",
            start.elapsed()
        );
        assert!(reduce(
            &encoded[..encoded.len() - 1],
            &trace.selected,
            &trace.scores
        )
        .is_err());
        encoded.push(0);
        assert!(reduce(&encoded, &trace.selected, &trace.scores).is_err());
        encoded.pop();
        let verification = std::time::Instant::now();
        reduce(&encoded, &trace.selected, &trace.scores).unwrap();
        eprintln!(
            "{n}-token CPU model reduction to embeddings and all lookup openings plus {} head openings {:?}",
            roots.len(),
            verification.elapsed()
        );
        return;
    }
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
    let (mut cert, groups) = model
        .trace_and_commit(&ids[..8], &[7], &key, [31; 32])
        .unwrap();
    assert_eq!(cert.selected, [198]);
    assert_eq!(cert.scores, [250973]);
    assert_eq!(groups.len(), 13);
    let previous_input_weights = layers[26].input_norm;
    let previous_qk = layers[26].qkv;
    let check =
        |tokens: &[u32], positions: &[u32], cert: &akita_gpu_prover::Trace, roots: &[[u8; 256]]| {
            let reduction = |r: &[[u8; 256]]| {
                akita_gpu_prover::reduce_greedy_head(
                    &table,
                    norm,
                    &layers,
                    embeddings,
                    [31; 32],
                    [19; 32],
                    tokens,
                    positions,
                    &cert.selected,
                    &cert.scores,
                    r,
                    cert.head_proof.as_ref().unwrap(),
                )
            };
            let start = std::time::Instant::now();
            let claims = reduction(roots).unwrap();
            let (point, claim) = (claims.hidden_point, claims.hidden_value);
            eprintln!(
                "{} selected positions, CPU model reduction through all blocks {:?}",
                positions.len(),
                start.elapsed()
            );
            let mut wrong = roots.to_vec();
            wrong[0][0] ^= 1;
            assert!(reduction(&wrong).is_err());
            use akita_config::proof_optimized::fp128::Field;
            let field = |v| unsafe { Field::from_canonical_u128(v) };
            for (top, &pos) in claims.down.iter().zip(positions) {
                let d = &top.blocks[0];
                if pos == 0 {
                    // Every head attends to the same single key, whose gap from the maximum is zero.
                    let [maximum, score, lower, upper] = d.previous_exp_interval;
                    assert_eq!((maximum, lower, upper), (score, 0, 31));
                    let at_zero = d
                        .previous_exp_point
                        .iter()
                        .fold(field(1), |w, &x| w * (field(1) - field(x)));
                    assert_eq!(field(d.previous_exp_histogram), at_zero);
                }
                let n = (pos as usize + 1) * 1024;
                let raw = &cert.residual(26).unwrap()[..n];
                let normalized: Vec<_> = raw
                    .chunks_exact(1024)
                    .flat_map(|row| {
                        let ss = row
                            .iter()
                            .map(|&x| (i64::from(x) * i64::from(x)) as u64)
                            .sum::<u64>();
                        let den = ((ss + 512) / 1024 + 268).isqrt() as i64;
                        row.iter().zip(previous_input_weights).map(move |(&x, &w)| {
                            let numerator = i64::from(x) * i64::from(w);
                            (numerator.signum() * ((numerator.abs() + den / 2) / den)) as i32
                        })
                    })
                    .collect();
                let mut post_reference = None;
                if pos == 0 {
                    // Rotation is the identity at position zero. Reconstruct both
                    // projections from checkpoint weights and check all four claims.
                    let round = |v: i64, d: i64| v.signum() * ((v.abs() + d / 2) / d);
                    // With one token each attention head returns its V row. Rebuild the gate
                    // from checkpoint weights, then open each address nibble in the Akita layout.
                    let project = |w: &[i16], x: &[i32]| -> Vec<i32> {
                        w.chunks_exact(x.len())
                            .map(|row| {
                                round(
                                    row.iter()
                                        .zip(x)
                                        .map(|(&w, &x)| i64::from(w) * i64::from(x))
                                        .sum(),
                                    16384,
                                ) as i32
                            })
                            .collect()
                    };
                    let v = project(previous_qk[2], &normalized);
                    let attention: Vec<_> = v
                        .chunks_exact(128)
                        .flat_map(|head| head.iter().chain(head).copied())
                        .collect();
                    let post: Vec<_> = project(layers[26].attention, &attention)
                        .into_iter()
                        .zip(raw)
                        .map(|(a, b)| a + b)
                        .collect();
                    let den = ((post
                        .iter()
                        .map(|&x| i64::from(x).pow(2) as u64)
                        .sum::<u64>()
                        + 512)
                        / 1024
                        + 268)
                        .isqrt() as i64;
                    let mlp: Vec<_> = post
                        .iter()
                        .zip(layers[26].post_norm)
                        .map(|(&x, &w)| round(i64::from(x) * i64::from(w), den) as i32)
                        .collect();
                    let keys: Vec<_> = project(layers[26].gate, &mlp)
                        .into_iter()
                        .map(|x| match round(i64::from(x), 64) {
                            i if i < -4096 => 8193,
                            i if i > 4096 => 8194,
                            i => i + 4096,
                        })
                        .collect();
                    post_reference = Some(post);
                    let mut digits = vec![16; 47 * 4096];
                    for n in 0..4 {
                        for (dst, k) in digits[n * 4096..].iter_mut().zip(&keys) {
                            *dst = ((k >> (4 * n)) & 15) as u8;
                        }
                    }
                    let pt: [u128; 16] = std::array::from_fn(|b| {
                        if b < 4 {
                            d.digit_point[3 - b]
                        } else {
                            d.address_point[15 - b]
                        }
                    });
                    let group = key.commit_resident(&digits).unwrap();
                    let opening = group.prepare_opening(&pt, b"gate address test").unwrap();
                    assert_eq!(opening.values[..4], d.digit_values);
                    akita_gpu_prover::verify_opening(
                        &akita_gpu_prover::VerifierKey::new([19; 32]),
                        b"gate address test",
                        &group.payload(),
                        &pt,
                        &opening.values,
                        &opening.proof(),
                    )
                    .unwrap();
                    for (side, (point, value)) in d.previous_head_norm.iter().enumerate() {
                        let weights = layers[26].head_norm[side];
                        let proj: Vec<_> = previous_qk[side]
                            .chunks_exact(1024)
                            .map(|w| {
                                round(
                                    w.iter()
                                        .zip(&normalized)
                                        .map(|(&w, &x)| i64::from(w) * i64::from(x))
                                        .sum(),
                                    16384,
                                )
                            })
                            .collect();
                        let heads: Vec<_> = proj
                            .chunks_exact(128)
                            .flat_map(|head| {
                                let den = ((head.iter().map(|x| (x * x) as u64).sum::<u64>() + 64)
                                    / 128
                                    + 268)
                                    .isqrt() as i64;
                                head.iter()
                                    .zip(weights)
                                    .map(move |(&x, &w)| round(x * i64::from(w), den))
                            })
                            .collect();
                        let rotated = [&d.previous_rotated_query, &d.previous_rotated_key][side];
                        for (coords, expected) in [(point, value), (&rotated.0, &rotated.1)] {
                            let mut a: Vec<_> = heads
                                .iter()
                                .map(|&x| {
                                    if x < 0 {
                                        field(0) - field(x.unsigned_abs() as u128)
                                    } else {
                                        field(x as u128)
                                    }
                                })
                                .collect();
                            for &r in coords {
                                let half = a.len() / 2;
                                for i in 0..half {
                                    a[i] = a[i] + field(r) * (a[i + half] - a[i]);
                                }
                                a.truncate(half);
                            }
                            assert_eq!(a.as_slice(), &[field(*expected)]);
                        }
                    }
                }
                for (values, coords, value) in [
                    (
                        &cert.residual(27).unwrap()[..n],
                        &top.previous_point,
                        top.previous_residual,
                    ),
                    (raw, &d.previous_attention_point, d.previous_block_input),
                    (normalized.as_slice(), &d.qkv_input.0, d.qkv_input.1),
                    (
                        normalized.as_slice(),
                        &d.previous_v_input_point,
                        d.previous_v_input,
                    ),
                ]
                .into_iter()
                .chain(post_reference.as_deref().map(|post| {
                    (
                        post,
                        &d.previous_attention_point,
                        d.previous_attention_residual,
                    )
                }))
                .chain(top.blocks.iter().enumerate().map(|(i, block)| {
                    (
                        &cert.residual(26 - i).unwrap()[..n],
                        &block.previous_input_point,
                        block.previous_input_value,
                    )
                })) {
                    let mut v: Vec<_> = values
                        .iter()
                        .map(|&x| {
                            if x < 0 {
                                field(0) - field(x.unsigned_abs() as u128)
                            } else {
                                field(x as u128)
                            }
                        })
                        .collect();
                    v.resize(n.next_power_of_two(), field(0));
                    for &p in coords {
                        let h = v.len() / 2;
                        for i in 0..h {
                            v[i] = v[i] + field(p) * (v[h + i] - v[i]);
                        }
                        v.truncate(h);
                    }
                    assert_eq!(v.as_slice(), &[field(value)]);
                }
            }
            let mut x = Vec::new();
            for (&pos, rms) in positions.iter().zip(claims.norm) {
                let row = &cert.residual(28).unwrap()[pos as usize * 1024..][..1024];
                let sum = row
                    .iter()
                    .map(|&v| (i64::from(v) * i64::from(v)) as u64)
                    .sum::<u64>();
                let den = ((sum + 512) / 1024 + 268).isqrt() as i64;
                assert_eq!(rms.position, pos);
                assert_eq!(rms.divisor, den as u64);
                let mut folded: Vec<_> = row
                    .iter()
                    .map(|&v| {
                        if v < 0 {
                            field(0) - field(v.unsigned_abs() as u128)
                        } else {
                            field(v as u128)
                        }
                    })
                    .collect();
                for t in rms.point {
                    let h = folded.len() / 2;
                    for i in 0..h {
                        folded[i] = folded[i] + field(t) * (folded[h + i] - folded[i]);
                    }
                    folded.truncate(h);
                }
                assert_eq!(folded[0], field(rms.residual));
                let mut numerators = Vec::with_capacity(1024);
                for (&v, &w) in row.iter().zip(norm) {
                    let raw = i64::from(v) * i64::from(w);
                    numerators.push(if raw < 0 {
                        field(0) - field(raw.unsigned_abs() as u128)
                    } else {
                        field(raw as u128)
                    });
                    let n = (raw.abs() + den / 2) / den;
                    x.push(field(if raw < 0 && n != 0 {
                        MODULUS - n as u128
                    } else {
                        n as u128
                    }));
                }
                for &t in &point[point.len() - 10..] {
                    let h = numerators.len() / 2;
                    for j in 0..h {
                        numerators[j] =
                            numerators[j] + field(t) * (numerators[j + h] - numerators[j]);
                    }
                    numerators.truncate(h);
                }
                assert_eq!(numerators[0], field(rms.numerator));
            }
            x.resize(x.len().next_power_of_two(), field(0));
            for r in point {
                let n = x.len() / 2;
                for i in 0..n {
                    x[i] = x[i] + field(r) * (x[n + i] - x[i]);
                }
                x.truncate(n);
            }
            assert_eq!(x[0], field(claim));
            claims.margin_points
        };
    let points = check(
        &ids[..8],
        &[7],
        &cert,
        &groups.iter().map(|g| g.payload()).collect::<Vec<_>>(),
    );
    for ((g, point), margin) in groups
        .iter()
        .zip(&points)
        .zip(&cert.head_proof.as_ref().unwrap().margins)
    {
        let prefix = g.prepare_margin_opening(b"greedy").unwrap();
        assert_eq!(prefix.values.as_slice(), margin.values);
        akita_gpu_prover::reduce_root_range(
            [19; 32],
            b"greedy",
            &g.payload(),
            point,
            &margin.values,
            &prefix.root_prefix(),
        )
        .unwrap();
    }
    let roots: Vec<_> = groups.iter().map(|g| g.payload()).collect();
    let proof = cert.head_proof.as_mut().unwrap();
    let reject = |proof: &akita_gpu_prover::HeadProof| {
        assert!(akita_gpu_prover::reduce_greedy_head(
            &table,
            norm,
            &layers,
            embeddings,
            [31; 32],
            [19; 32],
            &ids[..8],
            &[7],
            &cert.selected,
            &cert.scores,
            &roots,
            proof,
        )
        .is_err());
    };
    let masks = &proof.row_statistics[(710 + 27 * 32) * 8..][..27];
    let slots = masks
        .iter()
        .map(|m| {
            2 + 23 * (8usize * 11).div_ceil(47)
                + 2 * (8usize * 13).div_ceil(47)
                + (8 * (*m as u32).count_ones() as usize).div_ceil(47)
                + (52 + (m >> 32).count_ones() as usize).div_ceil(47)
        })
        .sum::<usize>();
    assert_eq!(
        proof.row_statistics.len(),
        (710 + 27 * 32) * 8 + 27 + 32 * (slots + 4 * (8usize * 11).div_ceil(47))
    );
    proof.row_statistics[0] ^= 1;
    reject(proof);
    proof.row_statistics[0] ^= 1;
    for at in [710 * 8, (710 + 16) * 8] {
        proof.row_statistics[at] ^= 1;
        reject(proof);
        proof.row_statistics[at] ^= 1;
    }
    let last = proof.row_statistics.pop().unwrap();
    reject(proof);
    proof.row_statistics.push(last);
    // Row 7, independently computed from the checkpoint with NumPy integer attention.
    assert_eq!(
        proof.down[0].weighted_values.each_ref().map(|p| p.mass),
        [
            17265060, 18537405, 19734694, 17419124, 17649786, 18385529, 21306000, 34810684,
            19698683, 17444302, 17310742, 25318406, 17740580, 33302425, 29233254, 32772673
        ]
    );
    proof.down[0].weighted_values[2].rounds[1][0] ^= 1;
    reject(proof);
    proof.down[0].weighted_values[2].rounds[1][0] ^= 1;
    proof.down[0].weighted_values[1].value_remainder ^= 1;
    reject(proof);
    proof.down[0].weighted_values[1].value_remainder ^= 1;
    proof.down[0].weighted_values[0].key_evaluations[3] ^= 1;
    reject(proof);
    proof.down[0].weighted_values[0].key_evaluations[3] ^= 1;
    proof.down[0].weighted_values[1].score_interval[2] ^= 1;
    reject(proof);
    proof.down[0].weighted_values[1].score_interval[2] ^= 1;
    proof.down[0].weighted_values[0].histogram ^= 1;
    reject(proof);
    proof.down[0].weighted_values[0].histogram ^= 1;
    proof.down[0].weighted_values[0].qk.remainders[0] ^= 1;
    reject(proof);
    proof.down[0].weighted_values[0].qk.remainders[0] ^= 1;
    proof.down[0].weighted_values[2].key.evaluations[1] ^= 1;
    reject(proof);
    proof.down[0].weighted_values[2].key.evaluations[1] ^= 1;
    proof.down[0].weighted_values[2].key.normalized ^= 1;
    reject(proof);
    proof.down[0].weighted_values[2].key.normalized ^= 1;
    proof.down[0].weighted_values[1].rotation[1].normalized ^= 1;
    reject(proof);
    proof.down[0].weighted_values[1].rotation[1].normalized ^= 1;
    proof.down[0].weighted_values[0].query.norm_remainder ^= 1;
    reject(proof);
    proof.down[0].weighted_values[0].query.norm_remainder ^= 1;
    proof.down[0].weighted_values[0].query.block_normalized ^= 1;
    reject(proof);
    proof.down[0].weighted_values[0].query.block_normalized ^= 1;
    proof.down[0].weighted_values[0].qk.query ^= 1;
    reject(proof);
    proof.down[0].weighted_values[0].qk.query ^= 1;
    proof.down[0].weighted_values[0].remainder ^= 1;
    reject(proof);
    proof.down[0].weighted_values[0].remainder ^= 1;
    proof.down[0].input.blocks[26].digit_values[0] ^= 1;
    reject(proof);
    proof.down[0].input.blocks[26].digit_values[0] ^= 1;
    proof.down[0].input.blocks[26].addresses[3] ^= 1;
    reject(proof);
    proof.down[0].input.blocks[26].addresses[3] ^= 1;
    proof.down[0].input.blocks[26].silu_histogram ^= 1;
    reject(proof);
    proof.down[0].input.blocks[26].silu_histogram ^= 1;
    proof.down[0].input.blocks[26].causal.input_norm.residual ^= 1;
    reject(proof);
    proof.down[0].input.blocks[26].causal.input_norm.residual ^= 1;
    proof.down[0].input.blocks[0].causal.rotated_key ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].causal.rotated_key ^= 1;
    proof.down[0].input.blocks[0]
        .causal
        .qk_remainders
        .swap(0, 1);
    reject(proof);
    proof.down[0].input.blocks[0]
        .causal
        .qk_remainders
        .swap(0, 1);
    proof.down[0].input.blocks[0].causal.qkv_remainders[0] ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].causal.qkv_remainders[0] ^= 1;
    proof.down[0].input.blocks[0].causal.input_norm.residual ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].causal.input_norm.residual ^= 1;
    proof.down[0].input.blocks[0].causal.histogram ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].causal.histogram ^= 1;
    proof.down[0].input.blocks[0].causal.normalized ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].causal.normalized ^= 1;
    proof.down[0].input.blocks[0].causal.statistics[1] ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].causal.statistics[1] ^= 1;
    proof.down[0].input.blocks[0].causal.factors[0] ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].causal.factors[0] ^= 1;
    proof.down[0].input.blocks[0].attention_projection.activated ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].attention_projection.activated ^= 1;
    proof.down[0].input.blocks[0].post.residual ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].post.residual ^= 1;
    proof.down[0].input.blocks[0].hidden ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].hidden ^= 1;
    proof.down[0].input.blocks[0].factors[1] ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].factors[1] ^= 1;
    proof.down[0].input.blocks[0].projection.activated ^= 1;
    reject(proof);
    proof.down[0].input.blocks[0].projection.activated ^= 1;
    proof.down[0].input.norm.residual ^= 1;
    reject(proof);
    proof.down[0].input.norm.residual ^= 1;
    proof.down[0].input.norm.evaluations[3] ^= 1;
    reject(proof);
    proof.down[0].input.norm.evaluations[3] ^= 1;
    proof.down[0].input.value ^= 1;
    reject(proof);
    proof.down[0].input.value ^= 1;
    proof.down[0].middle.residual ^= 1;
    reject(proof);
    proof.down[0].middle.residual ^= 1;
    proof.down[0].attention ^= 1;
    reject(proof);
    proof.down[0].attention ^= 1;
    proof.down[0].selectors[2] ^= 1;
    reject(proof);
    proof.down[0].selectors[2] ^= 1;
    proof.down[0].interval_slacks[3] ^= 1;
    reject(proof);
    proof.down[0].interval_slacks[3] ^= 1;
    proof.down[0].lookup_value ^= 1;
    reject(proof);
    proof.down[0].lookup_value ^= 1;
    proof.down[0].preactivation ^= 1;
    reject(proof);
    proof.down[0].preactivation ^= 1;
    proof.down[0].hidden ^= 1;
    reject(proof);
    proof.down[0].hidden ^= 1;
    proof.down[0].factors[0] ^= 1;
    reject(proof);
    proof.down[0].factors[0] ^= 1;
    proof.down[0].gate ^= 1;
    reject(proof);
    proof.down[0].gate ^= 1;
    proof.norm[0].remainder ^= 1;
    reject(proof);
    proof.norm[0].remainder ^= 1;
    proof.norm[0].sum ^= 1;
    reject(proof);
    proof.norm[0].sum ^= 1;
    proof.margins[0].values[0] ^= 1;
    reject(proof);
    proof.margins[0].values[0] ^= 1;
    proof.margins[0].rounds[15][2] ^= 1;
    reject(proof);
    let (multi, groups3) = model
        .trace_and_commit(&ids, &[31, 0, 6], &key, [31; 32])
        .unwrap();
    check(
        &ids,
        &[31, 0, 6],
        &multi,
        &groups3.iter().map(|g| g.payload()).collect::<Vec<_>>(),
    );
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
    // integer margins, MLP and attention rounding witnesses including both QK divisions, post-attention and final query projection, RMSNorm and RoPE rounding, SiLU intervals and variable-divisor attention rounding, then evaluate all 611 one-hot polynomials.
    assert!(String::from_utf8(digest.stdout)
        .unwrap()
        .contains("eb5e2cbe1c3d5c229f9b6748f8df9a2bd5f85f6241748bb6ee975376691733ed"));
}
