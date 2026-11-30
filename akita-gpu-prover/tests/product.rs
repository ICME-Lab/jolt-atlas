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
    let (mut cert, groups) = model
        .trace_and_commit(&ids[..8], &[7], &key, [31; 32])
        .unwrap();
    assert_eq!(cert.selected, [198]);
    assert_eq!(cert.scores, [250973]);
    assert_eq!(groups.len(), 12);
    // Quantize the verifier's public table independently of Metal.
    let location = Command::new("python3").args(["-c",r#"import json,sys
with open(sys.argv[1],'rb') as f:
 n=int.from_bytes(f.read(8),'little'); h=json.loads(f.read(n));print(*(8+n+h[name]['data_offsets'][0] for name in ['lm_head.weight','model.layers.27.mlp.down_proj.weight','model.layers.27.mlp.up_proj.weight','model.layers.27.mlp.gate_proj.weight','model.layers.27.self_attn.o_proj.weight','model.layers.27.self_attn.v_proj.weight','model.layers.27.self_attn.q_proj.weight','model.layers.27.self_attn.k_proj.weight','model.layers.26.mlp.down_proj.weight','model.layers.26.mlp.gate_proj.weight','model.layers.26.mlp.up_proj.weight','model.layers.26.self_attn.o_proj.weight','model.layers.26.self_attn.v_proj.weight','model.layers.26.self_attn.q_proj.weight','model.layers.26.self_attn.k_proj.weight']))"#]).arg(&path).output().unwrap();
    assert!(location.status.success());
    use std::io::{Read, Seek};
    let mut checkpoint = std::fs::File::open(&path).unwrap();
    let mut offsets = std::str::from_utf8(&location.stdout)
        .unwrap()
        .split_whitespace();
    let mut read_weights = |count: usize| {
        checkpoint
            .seek(std::io::SeekFrom::Start(
                offsets.next().unwrap().parse().unwrap(),
            ))
            .unwrap();
        let mut table = Vec::with_capacity(count);
        let mut buf = [0u8; 65536];
        for _ in 0..count * 2 / buf.len() {
            checkpoint.read_exact(&mut buf).unwrap();
            table.extend(buf.as_chunks::<2>().0.iter().map(|&b| {
                (f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16) * 16384.).round() as i16
            }));
        }
        table
    };
    let table = read_weights(151936 * 1024);
    let down = read_weights(1024 * 3072);
    let up = read_weights(3072 * 1024);
    let gate = read_weights(3072 * 1024);
    let attention = read_weights(1024 * 2048);
    let value = read_weights(1024 * 1024);
    let query = read_weights(2048 * 1024);
    let key_proj = read_weights(1024 * 1024);
    let previous_down = read_weights(1024 * 3072);
    let previous_gate = read_weights(3072 * 1024);
    let previous_up = read_weights(3072 * 1024);
    let previous_attention = read_weights(1024 * 2048);
    let previous_value = read_weights(1024 * 1024);
    let previous_qk = [read_weights(2048 * 1024), read_weights(1024 * 1024)];
    let weights=Command::new("python3").args(["-c",r#"import sys,json,struct
with open(sys.argv[1],'rb') as f:
 n=int.from_bytes(f.read(8),'little'); h=json.loads(f.read(n));
 for name,count in [('model.norm.weight',1024),('model.layers.27.self_attn.q_norm.weight',128),('model.layers.27.self_attn.k_norm.weight',128),('model.layers.27.post_attention_layernorm.weight',1024),('model.layers.27.input_layernorm.weight',1024),('model.layers.26.post_attention_layernorm.weight',1024),('model.layers.26.input_layernorm.weight',1024),('model.layers.26.self_attn.q_norm.weight',128),('model.layers.26.self_attn.k_norm.weight',128)]:
  f.seek(8+n+h[name]['data_offsets'][0]); v=struct.unpack('<%dH'%count,f.read(2*count))
  vals=[struct.unpack('<f',struct.pack('<I',i<<16))[0]*16384 for i in v];sys.stdout.buffer.write(struct.pack('<%di'%count,*(int(x+0.5) if x>=0 else int(x-0.5) for x in vals)))"#]).arg(&path).output().unwrap();
    assert!(weights.status.success());
    let norms: Vec<i32> = weights
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect();
    let norm: [i32; 1024] = norms[..1024].try_into().unwrap();
    let query_norm: [i32; 128] = norms[1024..1152].try_into().unwrap();
    let key_norm: [i32; 128] = norms[1152..1280].try_into().unwrap();
    let middle_weights: [i32; 1024] = norms[1280..2304].try_into().unwrap();
    let input_weights: [i32; 1024] = norms[2304..3328].try_into().unwrap();
    let previous_post_weights: [i32; 1024] = norms[3328..4352].try_into().unwrap();
    let previous_qk_norm: [&[i32; 128]; 2] = [
        norms[5376..5504].try_into().unwrap(),
        norms[5504..5632].try_into().unwrap(),
    ];
    let previous_input_weights: &[i32; 1024] = norms[4352..5376].try_into().unwrap();
    use akita_gpu_prover::LayerWeights;
    let final_layer = LayerWeights {
        qkv: [&query, &key_proj, &value],
        head_norm: [&query_norm, &key_norm],
        attention: &attention,
        gate: &gate,
        up: &up,
        down: &down,
        input_norm: &input_weights,
        post_norm: &middle_weights,
    };
    let previous_layer = LayerWeights {
        qkv: [&previous_qk[0], &previous_qk[1], &previous_value],
        head_norm: previous_qk_norm,
        attention: &previous_attention,
        gate: &previous_gate,
        up: &previous_up,
        down: &previous_down,
        input_norm: previous_input_weights,
        post_norm: &previous_post_weights,
    };
    let check =
        |tokens: &[u32], positions: &[u32], cert: &akita_gpu_prover::Trace, roots: &[[u8; 256]]| {
            let reduction = |r: &[[u8; 256]]| {
                akita_gpu_prover::reduce_greedy_head(
                    &table,
                    &norm,
                    &final_layer,
                    &previous_layer,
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
                "{} selected positions, CPU head reduction {:?}",
                positions.len(),
                start.elapsed()
            );
            let mut wrong = roots.to_vec();
            wrong[0][0] ^= 1;
            assert!(reduction(&wrong).is_err());
            use akita_config::proof_optimized::fp128::Field;
            let field = |v| unsafe { Field::from_canonical_u128(v) };
            for (d, &pos) in claims.down.iter().zip(positions) {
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
                if pos == 0 {
                    // Rotation is the identity at position zero. Reconstruct both
                    // projections from checkpoint weights and check all four claims.
                    let round = |v: i64, d: i64| v.signum() * ((v.abs() + d / 2) / d);
                    for (side, (point, value)) in d.previous_head_norm.iter().enumerate() {
                        let weights = &norms[5376 + 128 * side..][..128];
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
                        &d.previous_point,
                        d.previous_residual,
                    ),
                    (raw, &d.previous_attention_point, d.previous_block_input),
                    (raw, &d.previous_input_point, d.previous_input_value),
                    (normalized.as_slice(), &d.qkv_input.0, d.qkv_input.1),
                    (
                        normalized.as_slice(),
                        &d.previous_v_input_point,
                        d.previous_v_input,
                    ),
                ] {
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
                for (&v, &w) in row.iter().zip(&norm) {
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
            &norm,
            &final_layer,
            &previous_layer,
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
    proof.down[0].input.causal.rotated_key ^= 1;
    reject(proof);
    proof.down[0].input.causal.rotated_key ^= 1;
    proof.down[0].input.causal.qk_remainders.swap(0, 1);
    reject(proof);
    proof.down[0].input.causal.qk_remainders.swap(0, 1);
    proof.down[0].input.causal.qkv_remainders[0] ^= 1;
    reject(proof);
    proof.down[0].input.causal.qkv_remainders[0] ^= 1;
    proof.down[0].input.causal.input_norm.residual ^= 1;
    reject(proof);
    proof.down[0].input.causal.input_norm.residual ^= 1;
    proof.down[0].input.causal.histogram ^= 1;
    reject(proof);
    proof.down[0].input.causal.histogram ^= 1;
    proof.down[0].input.causal.normalized ^= 1;
    reject(proof);
    proof.down[0].input.causal.normalized ^= 1;
    proof.down[0].input.causal.statistics[1] ^= 1;
    reject(proof);
    proof.down[0].input.causal.statistics[1] ^= 1;
    proof.down[0].input.causal.factors[0] ^= 1;
    reject(proof);
    proof.down[0].input.causal.factors[0] ^= 1;
    proof.down[0].input.attention_projection.activated ^= 1;
    reject(proof);
    proof.down[0].input.attention_projection.activated ^= 1;
    proof.down[0].input.post.residual ^= 1;
    reject(proof);
    proof.down[0].input.post.residual ^= 1;
    proof.down[0].input.hidden ^= 1;
    reject(proof);
    proof.down[0].input.hidden ^= 1;
    proof.down[0].input.factors[1] ^= 1;
    reject(proof);
    proof.down[0].input.factors[1] ^= 1;
    proof.down[0].input.projection.activated ^= 1;
    reject(proof);
    proof.down[0].input.projection.activated ^= 1;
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
    // integer margins, MLP and attention rounding witnesses plus SiLU intervals and variable-divisor attention rounding, then evaluate all 564 one-hot polynomials.
    assert!(String::from_utf8(digest.stdout)
        .unwrap()
        .contains("18297cc0a8562d45c0aa53f59432cd1a4066a0a50ef2720cfa44033c12cf6ba4"));
    if let Some(path) = std::env::var_os("QWEN3_TOKENS") {
        let text = std::fs::read_to_string(path).unwrap();
        let tokens = text
            .split_whitespace()
            .map(|t| t.parse::<u32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(tokens.len(), 1024);
        let start = std::time::Instant::now();
        let (trace, groups) = model
            .trace_and_commit(&tokens, &[1023], &key, [31; 32])
            .unwrap();
        assert_eq!(groups.len(), 13);
        eprintln!(
            "1024-token trace + partial reverse proof through block 26 QKV projections and residual input wall {:?}, GPU {:.3} ms, token {:?}",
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
            proofs.push(prep.recursive_range_prefix());
            gpu_ms += prep.gpu_seconds * 1000.;
        }
        eprintln!(
            "1024-token greedy PCS through second successor range check: {:?}, GPU {:.3} ms, combined wall {:?}",
            second.elapsed(),
            gpu_ms,
            start.elapsed()
        );
        use akita_config::proof_optimized::fp128::Field;
        let matrix = akita_types::derive_public_matrix_prefix::<Field>(
            6063 * 128,
            &akita_types::AkitaSetupSeed::shake256_paged_v1([19; 32]),
        );
        let matrix: Vec<_> = matrix
            .as_field_slice()
            .iter()
            .map(|x| x.to_canonical_u128())
            .collect();
        let roots: Vec<_> = groups.iter().map(|g| g.payload()).collect();
        let head = trace.head_proof.as_ref().unwrap();
        let verification = std::time::Instant::now();
        let claims = akita_gpu_prover::reduce_greedy_head(
            &table,
            &norm,
            &final_layer,
            &previous_layer,
            [31; 32],
            [19; 32],
            &tokens,
            &[1023],
            &trace.selected,
            &trace.scores,
            &roots,
            head,
        )
        .unwrap();
        for (i, proof) in proofs.iter().enumerate() {
            akita_gpu_prover::reduce_recursive_range(
                [19; 32],
                b"greedy",
                &roots[i],
                &claims.margin_points[i],
                &head.margins[i].values,
                proof,
                &matrix,
            )
            .unwrap();
        }
        eprintln!(
            "1024-token CPU head and {} recursive range reductions {:?}",
            roots.len(),
            verification.elapsed()
        );
    }
}
