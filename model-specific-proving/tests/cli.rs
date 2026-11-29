#![cfg(feature = "safetensors-weights")]

use model_specific_proving::{models::ModelWeights, ops::GreedyConfig};
use std::{io::Cursor, path::Path, process::Command};

#[test]
fn checked_range_selects_prediction_positions() {
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3-tiny");
    let weights = ModelWeights::from_safetensors(&model, 14).unwrap();
    let mut tokens = vec![17];
    for _ in 0..3 {
        let n = tokens.len();
        let m = weights.model(n).unwrap();
        let next = m
            .prove_greedy_to(
                &tokens,
                &GreedyConfig {
                    positions: n - 1..n,
                },
                Cursor::new(Vec::new()),
            )
            .unwrap()
            .unwrap();
        tokens.push(next);
    }
    let run = |range: Option<&str>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_prove-model"));
        command.arg(&model).arg("14");
        if let Some(range) = range {
            command.args(["--check-range", range]);
        }
        command
            .args(tokens.iter().map(usize::to_string))
            .output()
            .unwrap()
    };
    for (range, has_next) in [("0:3", false), ("2:3", false), ("3:4", true), ("0:4", true)] {
        let result = run(Some(range));
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let next: Option<usize> = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(next.is_some(), has_next);
    }
    for range in [
        None,
        Some("0:0"),
        Some("3:2"),
        Some("0:5"),
        Some("1"),
        Some("a:2"),
        Some("1:2:3"),
    ] {
        let result = run(range);
        assert!(!result.status.success());
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(error.contains("range"), "{error}");
    }
}
