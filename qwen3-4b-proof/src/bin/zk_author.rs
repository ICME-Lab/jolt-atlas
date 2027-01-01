//! CLI prover, verifier, and schedule planner for statistical-ZK Whiteout Qwen3-4B (`Q64Ext2Profile`).
//!
//! Subcommands:
//!   zk_author plan [V0 V1 V2 CUT D_RES]
//!   zk_author prove REQUEST_JSON WITNESS_DIR OUT_PROOF OUT_STMT [--vars 26,30,32] [--cut 4] [--d-res 256] [--seed-hex HEX] [--edge-in N] [--edge-out N] [--dim-log2 9|10]
//!   zk_author verify STMT_JSON PROOF_FILE [--vars 26,30,32] [--cut 4] [--d-res 256]

use akita_cpu_backend::CpuBackend;
use jolt_field::Ring;
use qwen3_4b_proof::model::{H, PIN, T, V};
use qwen3_4b_proof::policy::{Policy, Request};
use qwen3_4b_proof::zk::gpu_source::GpuZkRuntime;
use qwen3_4b_proof::zk::schedule::ZkJointBundle;
use qwen3_4b_proof::zk::token_commit::Q64TokenCommitter;
use qwen3_4b_proof::zk::transformer::compute_full_transformer_pad_layout;
use qwen3_4b_proof::zk::zero_leak::{PrivateEditEntry, PrivateJumpEntry, PrivateShortlistEntry};
use qwen3_4b_proof::zk::{
    build_verifier_setup, commit_model_group_with_gpu, commit_request_groups_with_gpu,
    commit_shared_io_tokens, compute_unified_pad_layout, prove_zk_inference,
    prove_zk_inference_with_committed_and_gpu, verify_zk_inference_with_setup, ZkAppGeometry,
    ZkAppWitness, ZkInferenceProof, ZkInferenceStatement,
};
use qwen3_akita::{E, F};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

fn parse_hex32(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 {
        return Err(format!("expected 64 hex chars, got {}", s.len()));
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)
            .map_err(|e| format!("invalid hex at byte {i}: {e}"))?;
    }
    Ok(out)
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn parse_vars(s: &str) -> Result<[usize; 3], String> {
    let parts: Vec<usize> = s
        .split(',')
        .map(|p| p.parse::<usize>().map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    if parts.len() != 3 {
        return Err(format!("expected 3 comma-separated vars, got {s}"));
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn load_edits(dir: &Path) -> Vec<PrivateEditEntry> {
    let Ok(bytes) = std::fs::read(dir.join("edits.bin")) else {
        return Vec::new();
    };
    bytes
        .as_chunks::<7>()
        .0
        .iter()
        .map(|c| PrivateEditEntry {
            u: u32::from_le_bytes(c[0..4].try_into().unwrap()),
            j: u16::from_le_bytes(c[4..6].try_into().unwrap()),
            sign: c[6] as i8,
        })
        .collect()
}

fn load_jumps(dir: &Path) -> Vec<PrivateJumpEntry> {
    let Ok(bytes) = std::fs::read(dir.join("jumps.bin")) else {
        return Vec::new();
    };
    bytes
        .as_chunks::<7>()
        .0
        .iter()
        .map(|c| PrivateJumpEntry {
            u: u32::from_le_bytes(c[0..4].try_into().unwrap()),
            j: u16::from_le_bytes(c[4..6].try_into().unwrap()),
            v: c[6] as i8,
        })
        .collect()
}

fn load_shortlists(dir: &Path) -> Vec<PrivateShortlistEntry> {
    let Ok(bytes) = std::fs::read(dir.join("shortlists.bin")) else {
        return Vec::new();
    };
    bytes
        .as_chunks::<26>()
        .0
        .iter()
        .map(|c| PrivateShortlistEntry {
            pos: u16::from_le_bytes(c[0..2].try_into().unwrap()),
            win_id: u32::from_le_bytes(c[2..6].try_into().unwrap()),
            win_raw: i64::from_le_bytes(c[6..14].try_into().unwrap()),
            cand_id: u32::from_le_bytes(c[14..18].try_into().unwrap()),
            cand_raw: i64::from_le_bytes(c[18..26].try_into().unwrap()),
        })
        .collect()
}

#[derive(Deserialize)]
struct BatchJob {
    name: String,
    request_json: String,
    witness_dir: String,
    out_proof: String,
    out_stmt: String,
    edge_in: u8,
    edge_out: u8,
    dim_log2: u8,
}

fn read_i16_table(path: &Path, len: usize, group_idx: usize) -> Arc<Vec<i16>> {
    if let Ok(mut file) = std::fs::File::open(path) {
        use std::io::Read;
        if let Ok(meta) = file.metadata() {
            if meta.len() >= (len as u64) * 2 {
                let mut vals = Vec::with_capacity(len);
                let mut buf = vec![0u8; 32 << 20];
                let mut remaining = len * 2;
                while remaining > 0 {
                    let take = remaining.min(buf.len());
                    if file.read_exact(&mut buf[..take]).is_err() {
                        break;
                    }
                    for &c in buf[..take].as_chunks::<2>().0 {
                        vals.push(i16::from_le_bytes(c));
                    }
                    remaining -= take;
                }
                if vals.len() == len {
                    return Arc::new(vals);
                }
            }
        }
    }
    Arc::new(
        (0..len)
            .map(|k| (((k * (group_idx + 3) + 19) % 2000) as i16) - 1000)
            .collect(),
    )
}

#[derive(Serialize)]
struct SharedOpeningDump {
    seed_hex: String,
    padded_dim_log2: u8,
    edge_in: u8,
    edge_out: u8,
    c_in_hex: String,
    c_out_hex: String,
    tok_in: Vec<u32>,
    tok_out: Vec<u32>,
    salt_in: Vec<i8>,
    salt_out: Vec<i8>,
}

#[derive(Serialize)]
struct ReceiptReport {
    profile: &'static str,
    vars: [usize; 3],
    cut_level: u32,
    d_res: usize,
    padded_dim_log2: u8,
    edge_in: u8,
    edge_out: u8,
    c_in_hex: String,
    c_out_hex: String,
    prompt_tokens_len: usize,
    response_tokens_len: usize,
    edits_live: usize,
    jumps_live: usize,
    shortlists_live: usize,
    num_pads: usize,
    num_operand_pads: usize,
    sigma_param: u32,
    z_linf_bound: u32,
    nu_z: usize,
    prove_ms: f64,
    forward_ms: f64,
    commit_ms: f64,
    pad_commit_ms: f64,
    app_iop_ms: f64,
    masked_prefix_ms: f64,
    gpu_eval_mle_ms: f64,
    gpu_pack_ms: f64,
    gpu_fold_ms: f64,
    gpu_pack_calls: u64,
    gpu_fold_calls: u64,
    sigma_ms: f64,
    completion_ms: f64,
    sigma_attempts: usize,
    verify_ms: f64,
    proof_bytes: usize,
    size_breakdown: qwen3_4b_proof::zk::ZkProofSizeBreakdown,
    tamper_checks_passed: usize,
}

fn run_main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage:\n  zk_author plan [V0,V1,V2 CUT D_RES]\n  zk_author prove REQUEST_JSON WITNESS_DIR OUT_PROOF OUT_STMT [options]\n  zk_author verify STMT_JSON PROOF_FILE [options]"
        );
        std::process::exit(2);
    }
    let mut vars = [13usize, 13, 13];
    let mut cut_level = 3u32;
    let mut d_res = 128usize;
    let mut seed = [0x42u8; 32];
    let mut edge_in = 0u8;
    let mut edge_out = 1u8;
    let mut dim_log2 = 9u8;
    let mut rng_seed = [0x5au8; 32];
    let mut prod_geom = false;
    let mut full_transformer = false;
    let mut model_weights_path: Option<String> = None;
    let mut reg_path: Option<String> = None;
    let mut gpu_lib_path: Option<String> = std::env::var("Q4_ZK_GPU_LIB").ok();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--vars" => {
                i += 1;
                vars = parse_vars(&args[i])?;
            }
            "--cut" => {
                i += 1;
                cut_level = args[i].parse()?;
            }
            "--d-res" => {
                i += 1;
                d_res = args[i].parse()?;
            }
            "--seed-hex" => {
                i += 1;
                seed = parse_hex32(&args[i])?;
            }
            "--rng-hex" => {
                i += 1;
                rng_seed = parse_hex32(&args[i])?;
            }
            "--edge-in" => {
                i += 1;
                edge_in = args[i].parse()?;
            }
            "--edge-out" => {
                i += 1;
                edge_out = args[i].parse()?;
            }
            "--dim-log2" => {
                i += 1;
                dim_log2 = args[i].parse()?;
            }
            "--production-geom" => {
                prod_geom = true;
            }
            "--full-transformer" => {
                full_transformer = true;
            }
            "--model-weights" => {
                i += 1;
                model_weights_path = Some(args[i].clone());
            }
            "--reg" => {
                i += 1;
                reg_path = Some(args[i].clone());
            }
            "--gpu-lib" => {
                i += 1;
                gpu_lib_path = Some(args[i].clone());
            }
            _ => {}
        }
        i += 1;
    }

    let geom = if prod_geom {
        ZkAppGeometry::PRODUCTION_4B
    } else {
        ZkAppGeometry::COMPACT_TEST
    };

    match args[1].as_str() {
        "plan" => {
            if args.len() >= 5 && !args[2].starts_with("--") {
                vars = parse_vars(&args[2])?;
                cut_level = args[3].parse()?;
                d_res = args[4].parse()?;
            }
            let t0 = Instant::now();
            let bundle = ZkJointBundle::plan(vars, cut_level, d_res)?;
            let pad_layout = if full_transformer {
                compute_full_transformer_pad_layout(&bundle, geom)?
            } else {
                compute_unified_pad_layout(&bundle, geom)?
            };
            let (plan, _pad_params, _sigma, _harness) = bundle.build_zk_tail(&pad_layout)?;
            eprintln!(
                "planned full_transformer={full_transformer} vars={vars:?} cut={cut_level} d_res={d_res} in {:.2}s: pads={}, aux={}, ops={}, nu_z={}, sigma={}, z_linf={}",
                t0.elapsed().as_secs_f64(),
                pad_layout.num_pads,
                pad_layout.auxiliary.len(),
                pad_layout.operand_pads.len(),
                plan.projection.nu_z(),
                plan.sigma,
                plan.z_linf_bound,
            );
            Ok(())
        }
        "prove" => {
            if args.len() < 6 {
                return Err("prove requires REQUEST_JSON WITNESS_DIR OUT_PROOF OUT_STMT".into());
            }
            let req = Request::read(Path::new(&args[2])).map_err(|e| e.to_string())?;
            let wit_dir = Path::new(&args[3]);
            let out_proof_path = Path::new(&args[4]);
            let out_stmt_path = Path::new(&args[5]);

            let bundle = ZkJointBundle::plan(vars, cut_level, d_res)?;
            let pad_layout = compute_unified_pad_layout(&bundle, geom)?;
            let (plan, pad_params, sigma, harness) = bundle.build_zk_tail(&pad_layout)?;
            let v_setup =
                build_verifier_setup(&bundle, &pad_layout, pad_params, sigma.clone(), &harness)?;

            let mut tok_in: Vec<u32> = req.ids().collect();
            let cap = 1usize << dim_log2;
            if tok_in.len() > cap {
                return Err(
                    format!("input token length {} exceeds 2^{dim_log2}", tok_in.len()).into(),
                );
            }
            let mut tok_out = vec![0u32; T];
            let mut active = [0u8; T];
            let mut is_last = [0u8; T];
            let first = req.prompt.len() - 1;
            for (idx, &r) in req.response.iter().enumerate() {
                tok_out[first + idx] = r;
                active[first + idx] = 1;
                if idx + 1 == req.response.len() {
                    is_last[first + idx] = 1;
                }
            }

            let mut rng = ChaCha20Rng::from_seed(rng_seed);
            let (c_in, o_in, c_out, o_out) = commit_shared_io_tokens(
                seed,
                edge_in,
                &tok_in,
                edge_out,
                &req.response,
                dim_log2,
                &mut rng,
            )?;
            let committer = Q64TokenCommitter::new(seed, dim_log2)?;
            committer.verify_opening(&c_in, &o_in, edge_in, dim_log2)?;
            committer.verify_opening(&c_out, &o_out, edge_out, dim_log2)?;

            let edits = load_edits(wit_dir);
            let jumps = load_jumps(wit_dir);
            let mut shortlists = load_shortlists(wit_dir);
            if shortlists.is_empty() {
                shortlists = req
                    .response
                    .iter()
                    .enumerate()
                    .map(|(k, &win)| PrivateShortlistEntry {
                        pos: (first + k) as u16,
                        win_id: win,
                        win_raw: 12 << 22,
                        cand_id: (win + 1) % (V as u32),
                        cand_raw: 10 << 22,
                    })
                    .collect();
            }
            let mut cnt_bits = std::fs::read(wit_dir.join("cnt_bits.bin")).unwrap_or_default();
            cnt_bits.resize(1usize << geom.bool_bits, 0);
            for b in &mut cnt_bits {
                *b &= 1;
            }
            let emb_table: Vec<E> = (0..(1usize << 18))
                .map(|j| {
                    E::new(
                        F::from_u64((j as u64 * 17 + 3) % 1_000_003),
                        F::from_u64((j as u64 * 31 + 7) % 1_000_003),
                    )
                })
                .collect();
            let group_tables: [Arc<Vec<i16>>; 3] = std::array::from_fn(|g| {
                let len = 1usize << vars[g];
                let path = match g {
                    0 => wit_dir.join("late.i16"),
                    1 => wit_dir.join("trace.i16"),
                    _ => model_weights_path
                        .as_deref()
                        .map(std::path::PathBuf::from)
                        .unwrap_or_else(|| wit_dir.join("model.i16")),
                };
                if let Ok(mut file) = std::fs::File::open(&path) {
                    use std::io::Read;
                    if let Ok(meta) = file.metadata() {
                        if meta.len() >= (len as u64) * 2 {
                            let mut vals = Vec::with_capacity(len);
                            let mut buf = vec![0u8; 32 << 20];
                            let mut remaining = len * 2;
                            while remaining > 0 {
                                let take = remaining.min(buf.len());
                                if file.read_exact(&mut buf[..take]).is_err() {
                                    break;
                                }
                                for &c in buf[..take].as_chunks::<2>().0 {
                                    vals.push(i16::from_le_bytes(c));
                                }
                                remaining -= take;
                            }
                            if vals.len() == len {
                                return Arc::new(vals);
                            }
                        }
                    }
                }
                Arc::new(
                    (0..len)
                        .map(|k| (((k * (g + 3) + 19) % 2000) as i16) - 1000)
                        .collect(),
                )
            });

            tok_in.resize(T, 0);
            let model_pin = parse_hex32(PIN)?;
            let stmt = ZkInferenceStatement {
                model_pin,
                c_in: c_in.clone(),
                c_out: c_out.clone(),
                padded_dim_log2: dim_log2,
                app_geometry: geom,
            };
            let wit = ZkAppWitness {
                cnt_bits: &cnt_bits,
                edits: &edits,
                jumps: &jumps,
                shortlists: &shortlists,
                tok_in: &tok_in,
                tok_out: &tok_out,
                active: &active,
                is_last: &is_last,
                emb_table: &emb_table,
            };

            let (proof, timings) = prove_zk_inference(
                &bundle,
                &pad_layout,
                pad_params,
                sigma,
                &harness,
                &stmt,
                &wit,
                group_tables,
                &mut rng,
            )?;

            let wire_bytes = proof.to_bytes()?;
            let breakdown = proof.size_breakdown()?;
            std::fs::write(out_proof_path, &wire_bytes)?;
            std::fs::write(out_stmt_path, serde_json::to_vec_pretty(&stmt)?)?;
            let opening_dump = SharedOpeningDump {
                seed_hex: to_hex(&seed),
                padded_dim_log2: dim_log2,
                edge_in,
                edge_out,
                c_in_hex: to_hex(&c_in.bytes),
                c_out_hex: to_hex(&c_out.bytes),
                tok_in: o_in.tokens.clone(),
                tok_out: o_out.tokens.clone(),
                salt_in: o_in.salt_digits.to_vec(),
                salt_out: o_out.salt_digits.to_vec(),
            };
            let opening_path = out_stmt_path.with_extension("openings.json");
            std::fs::write(&opening_path, serde_json::to_vec_pretty(&opening_dump)?)?;

            // Public-key-only verification + 3 negative tamper checks
            let decoded = ZkInferenceProof::from_bytes(&wire_bytes)?;
            let t_v = Instant::now();
            verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt, &decoded)?;
            let verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;

            let mut tamper_ok = 0usize;
            {
                let mut bad_stmt = stmt.clone();
                bad_stmt.c_in.bytes[0] ^= 1;
                assert!(verify_zk_inference_with_setup(
                    &bundle,
                    &pad_layout,
                    &v_setup,
                    &bad_stmt,
                    &decoded
                )
                .is_err());
                tamper_ok += 1;
            }
            {
                let mut bad_stmt = stmt.clone();
                bad_stmt.c_out.bytes[0] ^= 1;
                assert!(verify_zk_inference_with_setup(
                    &bundle,
                    &pad_layout,
                    &v_setup,
                    &bad_stmt,
                    &decoded
                )
                .is_err());
                tamper_ok += 1;
            }
            {
                let mut bad_proof = decoded.clone();
                bad_proof.akita_zk_proof.sigma.lift[0] ^= 0x10;
                assert!(verify_zk_inference_with_setup(
                    &bundle,
                    &pad_layout,
                    &v_setup,
                    &stmt,
                    &bad_proof
                )
                .is_err());
                tamper_ok += 1;
            }

            let report = ReceiptReport {
                profile: "Q64Ext2Profile (p = 2^64 - 59, E = F_{p^2}, 169-bit ADPS16 Q-SVP)",
                vars,
                cut_level,
                d_res,
                padded_dim_log2: dim_log2,
                edge_in,
                edge_out,
                c_in_hex: to_hex(&c_in.bytes),
                c_out_hex: to_hex(&c_out.bytes),
                prompt_tokens_len: req.prompt.len(),
                response_tokens_len: req.response.len(),
                edits_live: edits.len(),
                jumps_live: jumps.len(),
                shortlists_live: shortlists.len(),
                num_pads: pad_layout.num_pads,
                num_operand_pads: pad_layout.operand_pads.len(),
                sigma_param: plan.sigma,
                z_linf_bound: plan.z_linf_bound,
                nu_z: plan.projection.nu_z() as usize,
                prove_ms: timings.total_ms,
                forward_ms: 0.0,
                commit_ms: timings.commit_ms,
                pad_commit_ms: timings.pad_commit_ms,
                app_iop_ms: timings.app_iop_ms,
                masked_prefix_ms: timings.masked_prefix_ms,
                gpu_eval_mle_ms: 0.0,
                gpu_pack_ms: 0.0,
                gpu_fold_ms: 0.0,
                gpu_pack_calls: 0,
                gpu_fold_calls: 0,
                sigma_ms: timings.sigma_ms,
                completion_ms: timings.completion_ms,
                sigma_attempts: timings.sigma_attempts,
                verify_ms,
                proof_bytes: wire_bytes.len(),
                size_breakdown: breakdown,
                tamper_checks_passed: tamper_ok,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        "prove-batch" => {
            if args.len() < 4 {
                return Err("prove-batch requires JOBS_JSON OUT_SUMMARY_JSON [options]".into());
            }
            let jobs: Vec<BatchJob> = serde_json::from_slice(&std::fs::read(&args[2])?)?;
            let out_summary_path = Path::new(&args[3]);
            let t_setup = Instant::now();
            let bundle = ZkJointBundle::plan(vars, cut_level, d_res)?;
            let pad_layout = compute_unified_pad_layout(&bundle, geom)?;
            let (plan, pad_params, sigma, harness) = bundle.build_zk_tail(&pad_layout)?;
            let v_setup =
                build_verifier_setup(&bundle, &pad_layout, pad_params, sigma.clone(), &harness)?;
            let backend = CpuBackend::<F, E>::new(Arc::clone(&bundle.pcs_setup.expanded))?;
            let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;

            let model_path = model_weights_path
                .as_deref()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::path::PathBuf::from("work/weights.bin"));
            let reg_file = reg_path
                .as_deref()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::path::PathBuf::from("work/registration.bin"));
            let gpu_rt: Option<Arc<GpuZkRuntime>> = if let Some(ref so_p) = gpu_lib_path {
                let rt = GpuZkRuntime::load(Path::new(so_p), &model_path, &reg_file)?;
                Some(rt)
            } else {
                None
            };
            let t_m = Instant::now();
            let model_table = read_i16_table(&model_path, 1usize << vars[2], 2);
            let model_read_ms = t_m.elapsed().as_secs_f64() * 1000.0;
            let t_mc = Instant::now();
            let model_committed =
                commit_model_group_with_gpu(&bundle, &backend, &model_table, gpu_rt.as_ref())?;
            let model_commit_ms = t_mc.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "batch_ready gpu={} setup_ms={setup_ms:.1} model_read_ms={model_read_ms:.1} model_commit_ms={model_commit_ms:.1} vars={vars:?}",
                gpu_rt.is_some(),
            );

            let emb_table: Vec<E> = if let Some(ref gpu) = gpu_rt {
                // Real GPU-resident 4B W_emb projection!
                let proj_vec: Vec<E> = (0..H)
                    .map(|k| {
                        E::new(
                            F::from_u64((k as u64 * 13 + 5) % 1_000_003),
                            F::from_u64((k as u64 * 29 + 11) % 1_000_003),
                        )
                    })
                    .collect();
                gpu.project_emb(&proj_vec)?
            } else {
                (0..(1usize << 18))
                    .map(|j| {
                        E::new(
                            F::from_u64((j as u64 * 17 + 3) % 1_000_003),
                            F::from_u64((j as u64 * 31 + 7) % 1_000_003),
                        )
                    })
                    .collect()
            };
            let model_pin = parse_hex32(PIN)?;
            let mut rng = ChaCha20Rng::from_seed(rng_seed);
            let mut results = serde_json::Map::new();
            results.insert("gpu_enabled".into(), serde_json::json!(gpu_rt.is_some()));
            results.insert("setup_ms".into(), serde_json::json!(setup_ms));
            results.insert("model_read_ms".into(), serde_json::json!(model_read_ms));
            results.insert("model_commit_ms".into(), serde_json::json!(model_commit_ms));
            let mut job_reports = serde_json::Map::new();

            for job in &jobs {
                let req = Request::read(Path::new(&job.request_json)).map_err(|e| e.to_string())?;
                let wit_dir = Path::new(&job.witness_dir);
                let mut tok_in: Vec<u32> = req.ids().collect();
                let mut tok_out = vec![0u32; T];
                let mut active = [0u8; T];
                let mut is_last = [0u8; T];
                let first = req.prompt.len() - 1;
                for (idx, &r) in req.response.iter().enumerate() {
                    tok_out[first + idx] = r;
                    active[first + idx] = 1;
                    if idx + 1 == req.response.len() {
                        is_last[first + idx] = 1;
                    }
                }
                let (c_in, o_in, c_out, o_out) = commit_shared_io_tokens(
                    seed,
                    job.edge_in,
                    &tok_in,
                    job.edge_out,
                    &req.response,
                    job.dim_log2,
                    &mut rng,
                )?;
                let committer = Q64TokenCommitter::new(seed, job.dim_log2)?;
                committer.verify_opening(&c_in, &o_in, job.edge_in, job.dim_log2)?;
                committer.verify_opening(&c_out, &o_out, job.edge_out, job.dim_log2)?;

                let (edits, jumps, shortlists, cnt_bits, late_table, trace_table, forward_ms) =
                    if let Some(ref gpu) = gpu_rt {
                        gpu.reset_counters();
                        let req_bytes = qwen3_4b_proof::wire::input(&req);
                        let req_words: Vec<u32> = req_bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&b| u32::from_le_bytes(b))
                            .collect();
                        let keep = if req.policy == Policy::Greedy { 1 } else { 20 };
                        let ext = gpu.infer_and_extract(
                            &req_words,
                            req.live(),
                            req.response.len(),
                            keep,
                            geom.bool_bits,
                        )?;
                        let late = gpu.download_group(0, 1usize << vars[0])?;
                        let trace = gpu.download_group(1, 1usize << vars[1])?;
                        (
                            ext.edits,
                            ext.jumps,
                            ext.shortlists,
                            ext.cnt_bits,
                            late,
                            trace,
                            ext.forward_ms,
                        )
                    } else {
                        let edits = load_edits(wit_dir);
                        let jumps = load_jumps(wit_dir);
                        let mut shortlists = load_shortlists(wit_dir);
                        if shortlists.is_empty() {
                            shortlists = req
                                .response
                                .iter()
                                .enumerate()
                                .map(|(k, &win)| PrivateShortlistEntry {
                                    pos: (first + k) as u16,
                                    win_id: win,
                                    win_raw: 12 << 22,
                                    cand_id: (win + 1) % (V as u32),
                                    cand_raw: 10 << 22,
                                })
                                .collect();
                        }
                        let mut cnt_bits =
                            std::fs::read(wit_dir.join("cnt_bits.bin")).unwrap_or_default();
                        cnt_bits.resize(1usize << geom.bool_bits, 0);
                        for b in &mut cnt_bits {
                            *b &= 1;
                        }
                        let late_table =
                            read_i16_table(&wit_dir.join("late.i16"), 1usize << vars[0], 0);
                        let trace_table =
                            read_i16_table(&wit_dir.join("trace.i16"), 1usize << vars[1], 1);
                        (
                            edits,
                            jumps,
                            shortlists,
                            cnt_bits,
                            late_table,
                            trace_table,
                            0.0,
                        )
                    };
                let group_tables = [late_table, trace_table, Arc::clone(&model_table)];

                let t_rcm = Instant::now();
                let pre = commit_request_groups_with_gpu(
                    &bundle,
                    &backend,
                    &group_tables[0],
                    &group_tables[1],
                    (model_committed.0.clone(), model_committed.1.clone()),
                    gpu_rt.as_ref(),
                )?;
                let req_commit_ms = t_rcm.elapsed().as_secs_f64() * 1000.0;

                tok_in.resize(T, 0);
                let stmt = ZkInferenceStatement {
                    model_pin,
                    c_in: c_in.clone(),
                    c_out: c_out.clone(),
                    padded_dim_log2: job.dim_log2,
                    app_geometry: geom,
                };
                let wit = ZkAppWitness {
                    cnt_bits: &cnt_bits,
                    edits: &edits,
                    jumps: &jumps,
                    shortlists: &shortlists,
                    tok_in: &tok_in,
                    tok_out: &tok_out,
                    active: &active,
                    is_last: &is_last,
                    emb_table: &emb_table,
                };

                let (proof, mut timings) = prove_zk_inference_with_committed_and_gpu(
                    &bundle,
                    &backend,
                    pre,
                    &pad_layout,
                    pad_params,
                    sigma.clone(),
                    &harness,
                    &stmt,
                    &wit,
                    &group_tables,
                    gpu_rt.as_ref(),
                    &mut rng,
                )?;
                timings.commit_ms = req_commit_ms;
                timings.total_ms += req_commit_ms;

                let (gpu_eval_mle_ms, gpu_pack_ms, gpu_fold_ms, gpu_pack_calls, gpu_fold_calls) =
                    if let Some(ref gpu) = gpu_rt {
                        (
                            gpu.eval_mle_ns.load(Ordering::Relaxed) as f64 / 1e6,
                            gpu.pack_ns.load(Ordering::Relaxed) as f64 / 1e6,
                            gpu.fold_ns.load(Ordering::Relaxed) as f64 / 1e6,
                            gpu.pack_calls.load(Ordering::Relaxed),
                            gpu.fold_calls.load(Ordering::Relaxed),
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0, 0)
                    };

                let wire_bytes = proof.to_bytes()?;
                let breakdown = proof.size_breakdown()?;
                let out_proof_path = Path::new(&job.out_proof);
                let out_stmt_path = Path::new(&job.out_stmt);
                std::fs::write(out_proof_path, &wire_bytes)?;
                std::fs::write(out_stmt_path, serde_json::to_vec_pretty(&stmt)?)?;
                let opening_dump = SharedOpeningDump {
                    seed_hex: to_hex(&seed),
                    padded_dim_log2: job.dim_log2,
                    edge_in: job.edge_in,
                    edge_out: job.edge_out,
                    c_in_hex: to_hex(&c_in.bytes),
                    c_out_hex: to_hex(&c_out.bytes),
                    tok_in: o_in.tokens.clone(),
                    tok_out: o_out.tokens.clone(),
                    salt_in: o_in.salt_digits.to_vec(),
                    salt_out: o_out.salt_digits.to_vec(),
                };
                std::fs::write(
                    out_stmt_path.with_extension("openings.json"),
                    serde_json::to_vec_pretty(&opening_dump)?,
                )?;

                let decoded = ZkInferenceProof::from_bytes(&wire_bytes)?;
                let t_v = Instant::now();
                verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt, &decoded)?;
                let verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;

                let mut tamper_ok = 0usize;
                {
                    let mut bad = stmt.clone();
                    bad.c_in.bytes[0] ^= 1;
                    assert!(verify_zk_inference_with_setup(
                        &bundle,
                        &pad_layout,
                        &v_setup,
                        &bad,
                        &decoded
                    )
                    .is_err());
                    tamper_ok += 1;
                }
                {
                    let mut bad = stmt.clone();
                    bad.c_out.bytes[0] ^= 1;
                    assert!(verify_zk_inference_with_setup(
                        &bundle,
                        &pad_layout,
                        &v_setup,
                        &bad,
                        &decoded
                    )
                    .is_err());
                    tamper_ok += 1;
                }
                {
                    let mut bad = decoded.clone();
                    bad.akita_zk_proof.sigma.lift[0] ^= 0x10;
                    assert!(verify_zk_inference_with_setup(
                        &bundle,
                        &pad_layout,
                        &v_setup,
                        &stmt,
                        &bad
                    )
                    .is_err());
                    tamper_ok += 1;
                }

                let rep = ReceiptReport {
                    profile: "Q64Ext2Profile (p = 2^64 - 59, E = F_{p^2}, 169-bit ADPS16 Q-SVP)",
                    vars,
                    cut_level,
                    d_res,
                    padded_dim_log2: job.dim_log2,
                    edge_in: job.edge_in,
                    edge_out: job.edge_out,
                    c_in_hex: to_hex(&c_in.bytes),
                    c_out_hex: to_hex(&c_out.bytes),
                    prompt_tokens_len: req.prompt.len(),
                    response_tokens_len: req.response.len(),
                    edits_live: edits.len(),
                    jumps_live: jumps.len(),
                    shortlists_live: shortlists.len(),
                    num_pads: pad_layout.num_pads,
                    num_operand_pads: pad_layout.operand_pads.len(),
                    sigma_param: plan.sigma,
                    z_linf_bound: plan.z_linf_bound,
                    nu_z: plan.projection.nu_z() as usize,
                    prove_ms: timings.total_ms,
                    forward_ms,
                    commit_ms: timings.commit_ms,
                    pad_commit_ms: timings.pad_commit_ms,
                    app_iop_ms: timings.app_iop_ms,
                    masked_prefix_ms: timings.masked_prefix_ms,
                    gpu_eval_mle_ms,
                    gpu_pack_ms,
                    gpu_fold_ms,
                    gpu_pack_calls,
                    gpu_fold_calls,
                    sigma_ms: timings.sigma_ms,
                    completion_ms: timings.completion_ms,
                    sigma_attempts: timings.sigma_attempts,
                    verify_ms,
                    proof_bytes: wire_bytes.len(),
                    size_breakdown: breakdown,
                    tamper_checks_passed: tamper_ok,
                };
                eprintln!(
                    "[{}] prove={:.1}ms (fwd={:.1} req_cm={:.1} pad={:.1} iop={:.1}[mle={:.1}] pref={:.1}[pack={:.1}/{} fold={:.1}/{}] sig={:.1} comp={:.1} att={}) verify={:.2}ms bytes={} tamper={}/3",
                    job.name,
                    rep.prove_ms,
                    rep.forward_ms,
                    rep.commit_ms,
                    rep.pad_commit_ms,
                    rep.app_iop_ms,
                    rep.gpu_eval_mle_ms,
                    rep.masked_prefix_ms,
                    rep.gpu_pack_ms,
                    rep.gpu_pack_calls,
                    rep.gpu_fold_ms,
                    rep.gpu_fold_calls,
                    rep.sigma_ms,
                    rep.completion_ms,
                    rep.sigma_attempts,
                    rep.verify_ms,
                    rep.proof_bytes,
                    rep.tamper_checks_passed,
                );
                job_reports.insert(job.name.clone(), serde_json::to_value(&rep)?);
            }
            results.insert("jobs".into(), serde_json::Value::Object(job_reports));
            let text = serde_json::to_string_pretty(&serde_json::Value::Object(results))?;
            std::fs::write(out_summary_path, &text)?;
            println!("{text}");
            Ok(())
        }
        "verify" => {
            if args.len() < 4 {
                return Err("verify requires STMT_JSON PROOF_FILE".into());
            }
            let stmt: ZkInferenceStatement = serde_json::from_slice(&std::fs::read(&args[2])?)?;
            let wire_bytes = std::fs::read(&args[3])?;
            let proof = ZkInferenceProof::from_bytes(&wire_bytes)?;

            let bundle = ZkJointBundle::plan(vars, cut_level, d_res)?;
            let pad_layout = compute_unified_pad_layout(&bundle, stmt.app_geometry)?;
            let (_plan, pad_params, sigma, harness) = bundle.build_zk_tail(&pad_layout)?;
            let v_setup = build_verifier_setup(&bundle, &pad_layout, pad_params, sigma, &harness)?;

            let t_v = Instant::now();
            verify_zk_inference_with_setup(&bundle, &pad_layout, &v_setup, &stmt, &proof)?;
            let verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;
            eprintln!("verified_zk {:.3} ms {} bytes", verify_ms, wire_bytes.len());
            Ok(())
        }
        other => Err(format!("unknown subcommand: {other}").into()),
    }
}

fn main() {
    let status = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(run_main)
        .expect("spawn main worker")
        .join()
        .expect("worker panicked");
    if let Err(e) = status {
        eprintln!("zk_author error: {e}");
        std::process::exit(1);
    }
}
