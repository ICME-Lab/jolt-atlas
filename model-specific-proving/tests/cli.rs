#![cfg(feature = "safetensors-weights")]

use std::{path::Path, process::Command};

#[test]
fn prompt_length_selects_every_completion_position() {
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3-tiny");
    let run = |prompt: Option<&str>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_prove-model"));
        command.arg(&model).arg("14");
        if let Some(prompt) = prompt {
            command.args(["--prompt-tokens", prompt]);
        }
        command.args(["17", "42", "23", "61"]).output().unwrap()
    };
    for (prompt, positions) in [("1", 3), ("3", 1)] {
        let result = run(Some(prompt));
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
    for prompt in [None, Some("0"), Some("4"), Some("5")] {
        let result = run(prompt);
        assert!(!result.status.success());
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(error.contains("prompt"), "{error}");
    }
}
