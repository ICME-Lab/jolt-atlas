#![cfg(feature = "safetensors-weights")]

use std::{path::Path, process::Command};

#[test]
fn checked_range_selects_prediction_positions() {
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3-tiny");
    let run = |range: Option<&str>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_prove-model"));
        command.arg(&model).arg("14");
        if let Some(range) = range {
            command.args(["--check-range", range]);
        }
        command.args(["17", "42", "23", "61"]).output().unwrap()
    };
    for (range, positions) in [("0:3", 3), ("2:3", 1), ("3:4", 1), ("0:4", 4)] {
        let result = run(Some(range));
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let candidates: Vec<Vec<serde_json::Value>> =
            serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(candidates.len(), positions);
        assert!(candidates.iter().all(|row| row.len() == 8));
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
