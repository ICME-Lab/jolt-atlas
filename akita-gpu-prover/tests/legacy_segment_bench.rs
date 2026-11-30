#![cfg(target_os = "macos")]
use akita_gpu_prover::{Metal, MODULUS};

#[test]
#[ignore = "Metal Akita root commitment timing"]
fn measure_akita_root() {
    let metal = Metal::new().unwrap();
    for (variables, columns) in [(13, 2), (16, 47)] {
        measure_root_profile(&metal, variables, columns);
    }
}

fn measure_root_profile(metal: &Metal, variables: usize, columns: usize) {
    let addresses: Vec<_> = (0..columns * (1 << (variables - 4)))
        .map(|i| ((i * 19 + i / 7) % 17) as u8)
        .collect();
    let start = std::time::Instant::now();
    let key = metal
        .prepare_akita_root(variables, columns, [17; 32])
        .unwrap();
    let setup = start.elapsed();
    let start = std::time::Instant::now();
    let verifier = akita_gpu_prover::AkitaVerifier::new(variables, columns, [17; 32]).unwrap();
    let verifier_setup = start.elapsed();
    let mut samples = Vec::new();
    let mut prepare = Vec::new();
    let mut fold = Vec::new();
    let mut totals = Vec::new();
    let mut verification = Vec::new();
    let point = vec![37; variables];
    for trial in 0..6 {
        let total = std::time::Instant::now();
        let root = key.commit_resident(&addresses).unwrap();
        let commit_time = total.elapsed();
        assert_ne!(root.payload(), [0; 256]);
        let start = std::time::Instant::now();
        let opening = root.prepare_opening(&point).unwrap();
        let prepare_time = start.elapsed();
        assert_ne!(opening.payload, [0; 256]);
        let start = std::time::Instant::now();
        let proof = opening.fold_native(b"root-fold-timing").unwrap();
        let fold_time = start.elapsed();
        let total_time = total.elapsed();
        let started = std::time::Instant::now();
        verifier
            .verify(
                akita_gpu_prover::AkitaOpening {
                    session: b"root-fold-timing",
                    commitment: &root.payload(),
                    point: &point,
                    values: &opening.values,
                },
                &proof.proof,
            )
            .unwrap();
        let verification_time = started.elapsed();
        assert!(proof.resident_bytes() > 0);
        if trial == 0 {
            eprintln!(
                "{variables} vars, {columns} cols: setup={setup:?}, verifier setup={verifier_setup:?}, proof={} B, retained={} B",
                proof.proof.len(),
                proof.resident_bytes()
            );
        } else {
            fold.push(fold_time);
            samples.push(commit_time);
            prepare.push(prepare_time);
            totals.push(total_time);
            verification.push(verification_time);
        }
    }
    for (name, mut series) in [
        ("commit", samples),
        ("H", prepare),
        ("recursive folds and terminal opening", fold),
        ("total", totals),
        ("independent CPU verification", verification),
    ] {
        series.sort_unstable();
        eprintln!(
            "{columns} cols, {name}: median={:?}, samples={series:?}",
            series[2]
        );
    }
}

#[test]
#[ignore = "requires the public Qwen3-0.6B BF16 checkpoint"]
fn measure_qwen3_forward() {
    let path =
        std::env::var_os("QWEN3_CHECKPOINT").expect("set QWEN3_CHECKPOINT to model.safetensors");
    let path = std::path::Path::new(&path);
    let metal = Metal::new().unwrap();
    let start = std::time::Instant::now();
    let model = akita_gpu_prover::Qwen3::load(&metal, path).unwrap();
    let load = start.elapsed();
    let tokens = std::fs::read_to_string(
        std::env::var_os("QWEN3_TOKENS")
            .expect("set QWEN3_TOKENS to a whitespace-delimited token file"),
    )
    .unwrap()
    .split_whitespace()
    .map(|token| token.parse::<u32>().unwrap())
    .collect::<Vec<_>>();
    let lengths: Vec<_> = [8, 32, 128, 512, 1024]
        .into_iter()
        .filter(|&n| n <= tokens.len())
        .collect();
    for n in lengths {
        let mut times = Vec::new();
        let mut replays = Vec::new();
        for trial in 0..4 {
            let start = std::time::Instant::now();
            let trace = model.trace(&tokens[..n], &[n as u32 - 1]).unwrap();
            let elapsed = start.elapsed();
            assert_eq!(trace.selected.len(), 1);
            assert!(trace.selected[0] < 151936);
            let start = std::time::Instant::now();
            for layer in (0..28).rev() {
                model.replay_layer(&trace, layer, n as u32 - 1).unwrap();
            }
            let replay = start.elapsed();
            if trial == 0 {
                eprintln!(
                    "checkpoint load={load:?}, n={n}, token={}, residual bytes={}",
                    trace.selected[0],
                    trace.residual_bytes()
                );
            } else {
                times.push(elapsed);
                replays.push(replay);
            }
        }
        times.sort_unstable();
        replays.sort_unstable();
        eprintln!("n={n}: forward median={:?}, samples={times:?}", times[1]);
        eprintln!(
            "n={n}: 28-layer replay median={:?}, samples={replays:?}",
            replays[1]
        );
    }
}
