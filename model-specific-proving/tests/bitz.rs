#![cfg(feature = "safetensors-weights")]

use std::{io::Cursor, path::Path};

use model_specific_proving::{models::ModelWeights, ops::GreedyConfig};

#[test]
fn proves_gpt2_tiny_with_world_bitz() {
    prove("gpt2-tiny", &[17, 42]);
}

#[test]
fn proves_qwen2_tiny_with_world_bitz() {
    prove("qwen2-tiny", &[17, 42, 23]);
}

fn prove(name: &str, tokens: &[usize]) {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../models")
        .join(name);
    let weights = ModelWeights::from_safetensors(&directory, 14).unwrap();
    let model = weights.model(tokens.len()).unwrap();
    let cfg = GreedyConfig {
        positions: tokens.len() - 1..tokens.len(),
    };
    let mut proof = Cursor::new(Vec::new());
    let next = model.prove_greedy_to(tokens, &cfg, &mut proof).unwrap();
    model
        .verify_greedy_from(tokens, &cfg, next, &mut proof)
        .unwrap();
    let wrong = Some((next.unwrap() + 1) % model.vocab_size());
    assert!(model
        .verify_greedy_from(tokens, &cfg, wrong, proof)
        .is_err());
}
