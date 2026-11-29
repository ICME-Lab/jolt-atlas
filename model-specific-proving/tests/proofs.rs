use std::io::Cursor;

use model_specific_proving::{
    models::{Architecture, Layer, Model, PublicEmbeddings},
    ops::{
        Activation, Attention, GreedyConfig, Mlp, NormalizationKind, NormalizationParameters,
        Projection, SoftmaxMask, SoftmaxTables,
    },
};

fn fixture(decoder: bool, rows: usize, layers: usize, gated: bool) -> Model<'static> {
    fixture_with_scores(decoder, rows, layers, gated, false)
}

fn fixture_with_scores(
    decoder: bool,
    rows: usize,
    layers: usize,
    gated: bool,
    varied: bool,
) -> Model<'static> {
    let zero = Projection {
        weights: &[0; 4],
        bias: &[0; 2],
    };
    let qk = if varied {
        Projection {
            weights: &[16, 0, 0, 0],
            bias: &[0, 0],
        }
    } else {
        zero
    };
    let norm = NormalizationParameters {
        kind: NormalizationKind::Layer,
        gain: &[4, 4],
        bias: &[0, 0],
        epsilon_variance_units: 4,
    };
    let layers = (0..layers)
        .map(|_| Layer {
            attention: Attention {
                queries: vec![qk],
                groups: vec![[qk, zero]],
                output: zero,
                rotary: None,
                factor: 1,
                mask: if decoder {
                    SoftmaxMask::Causal
                } else {
                    SoftmaxMask::Full
                },
                tables: SoftmaxTables {
                    probabilities: &[4, 0, 0, 0],
                    sums: &[4, 0, 0, 0],
                    limit: 4,
                },
            },
            mlp: Mlp {
                up: if gated {
                    Projection {
                        weights: &[0; 4],
                        bias: &[-12; 2],
                    }
                } else {
                    zero
                },
                gate: gated.then_some(Projection {
                    weights: &[0; 4],
                    bias: &[4; 2],
                }),
                down: if gated {
                    Projection {
                        weights: &[4, 0, 0, 0],
                        bias: &[0; 2],
                    }
                } else {
                    zero
                },
                activation: Activation {
                    lower: -2,
                    correction: if gated { &[0; 4] } else { &[1, 2, 3, 0] },
                },
            },
            attention_norm: norm,
            mlp_norm: norm,
        })
        .collect();
    let embeddings = PublicEmbeddings {
        width: 2,
        tokens: &[5, -4, -1, 8, 8, -1, 1, 3, -4, 5, 10, 1],
        positions: (rows <= 3).then_some(&[-1, 0, 1, 0, 0, 0]),
        segments: (!decoder).then_some(&[0, 0, 8, -8]),
    };
    let arch = if decoder {
        Architecture::Decoder { final_norm: norm }
    } else {
        Architecture::Encoder {
            embedding_norm: norm,
        }
    };
    Model::new(rows, 2, embeddings, layers, arch).unwrap()
}

fn config(positions: std::ops::Range<usize>) -> GreedyConfig {
    GreedyConfig { positions }
}

#[test]
fn proves_two_decoder_layers_with_grouped_advice() {
    let model = fixture(true, 3, 2, false);
    let tokens = [0, 1, 2];
    let cfg = config(2..3);
    let mut proof = Cursor::new(Vec::new());
    let next = model.prove_greedy_to(&tokens, &cfg, &mut proof).unwrap();
    model
        .verify_greedy_from(&tokens, &cfg, next, &mut proof)
        .unwrap();
    assert!(model
        .verify_greedy_from(&[0, 2, 2], &cfg, next, proof)
        .is_err());
}

#[test]
fn proves_causal_attention_across_lookup_tile_boundary() {
    for (rows, varied) in [(65, false), (128, false), (128, true)] {
        let model = fixture_with_scores(true, rows, 1, false, varied);
        let tokens: Vec<_> = (0..rows).map(|i| i % 6).collect();
        let cfg = config(rows - 1..rows);
        let mut proof = Cursor::new(Vec::new());
        let next = model.prove_greedy_to(&tokens, &cfg, &mut proof).unwrap();
        model
            .verify_greedy_from(&tokens, &cfg, next, proof)
            .unwrap();
    }
}

#[test]
fn checks_reply_tokens_and_picks_the_lower_id_on_ties() {
    let model = fixture(true, 3, 1, false);
    let tokens = [0, 0, 0];
    let cfg = config(0..3);
    let mut proof = Cursor::new(Vec::new());
    let next = model.prove_greedy_to(&tokens, &cfg, &mut proof).unwrap();
    assert_eq!(next, Some(5));
    model
        .verify_greedy_from(&tokens, &cfg, next, &mut proof)
        .unwrap();
    assert!(model
        .verify_greedy_from(&tokens, &cfg, Some(2), &mut proof)
        .is_err());
    assert!(model
        .verify_greedy_from(&[0, 2, 0], &cfg, next, &mut proof)
        .is_err());
    assert!(model
        .prove_greedy_to(&[0, 2, 0], &cfg, Cursor::new(Vec::new()))
        .is_err());
    assert!(model
        .verify_greedy_from(&tokens, &config(1..3), next, proof)
        .is_err());
    let tied = fixture(true, 1, 1, false);
    let cfg = config(0..1);
    let mut proof = Cursor::new(Vec::new());
    assert_eq!(
        tied.prove_greedy_to(&[0], &cfg, &mut proof).unwrap(),
        Some(0)
    );
    assert!(tied.verify_greedy_from(&[0], &cfg, Some(2), proof).is_err());
}

#[test]
fn streams_greedy_proof_and_reads_it_back() {
    let model = fixture(true, 3, 2, true);
    let tokens = [0, 1, 2];
    let cfg = config(2..3);
    let mut proof = Cursor::new(Vec::new());
    let next = model.prove_greedy_to(&tokens, &cfg, &mut proof).unwrap();
    model
        .verify_greedy_from(&tokens, &cfg, next, &mut proof)
        .unwrap();
    let bytes = proof.get_ref().clone();
    proof.get_mut().push(0);
    assert!(model
        .verify_greedy_from(&tokens, &cfg, next, proof)
        .is_err());
    assert!(model
        .verify_greedy_from(&tokens, &cfg, next, Cursor::new(&bytes[..bytes.len() - 1]))
        .is_err());
}

#[test]
fn activates_gate_before_multiplying_by_up_projection() {
    let model = fixture(true, 1, 1, true);
    let cfg = config(0..1);
    let mut proof = Cursor::new(Vec::new());
    let next = model.prove_greedy_to(&[0], &cfg, &mut proof).unwrap();
    assert_eq!(next, Some(1));
    model.verify_greedy_from(&[0], &cfg, next, proof).unwrap();
}
#[test]
fn proves_encoder_with_public_segments() {
    for rows in [3, 128] {
        let model = fixture(false, rows, 2, false);
        let tokens: Vec<_> = (0..rows).map(|i| i % 6).collect();
        let mut segments = vec![0; rows];
        segments[1] = 1;
        let mut proof = Cursor::new(Vec::new());
        let output = model
            .prove_to(&tokens, Some(&segments), &mut proof)
            .unwrap();
        assert_eq!(model.cls(&output).unwrap().len(), 2);
        model
            .verify_from(&tokens, Some(&segments), &output, &mut proof)
            .unwrap();
        segments[1] = 0;
        assert!(model
            .verify_from(&tokens, Some(&segments), &output, proof)
            .is_err());
    }
}

#[test]
fn accepts_tiled_attention_beyond_dense_column_limit() {
    let _ = fixture(true, 16385, 1, false);
}
