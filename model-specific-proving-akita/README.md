# Akita Transformer proving

An independent crate for the Akita implementation of Transformer execution,
Sumcheck-chain proving and verification. It has its own Cargo workspace and no
BitZ or HyperKZG dependency. The existing `model-specific-proving` crate is unchanged.
This is ordinary proving, not zero knowledge. Akita alone does not hide the witness.

## Recovered configuration

The source is restored from `2fdf294ce` (the optimized Akita path before
layer-checkpoint experiments), with the faster integer projection kernels from `032fd5fe3`.
The preserved grouping and schedules use:

- K=16 one-hot commitments for both range digits and lookup addresses.
- `AkitaChunkProfile::new(8, 2)` and the bundled validated schedule catalog.
- Separate buckets by padded domain size, packed cycles, and supported group widths.
- Four sparse row-folding rounds before expanding the reduced working arrays.
- One batch opening per group after model and lookup claims have been reduced.
- No commitments to intermediate model activations to resolve fanout.
- Jolt fork `5022101f9a38cff9c9b26289f0c27b124d0602d0`, including its fast CPU trace path.
- Akita catalog revision `5668262bcc0e8ddef005051fa66ad84255431294`.

This restores the retained optimized configuration; it is not a new claim that
one schedule is fastest for every model and token count. Historical temporary
benchmark logs were not retained. No new performance measurements are claimed.
The optional `metal` feature retains the historical supported K=16 GPU kernels;
the CPU configuration is the default.

The restored Softmax relation now gives its row constraints an independent
random coefficient. Custom activation tables must keep the complete saturated
i32 computation in range. Proof domain tags are separate from the original crate.

## Run

Model weights are read from `config.json` and `model.safetensors`. Decoder runs
return and prove Top-8 at the last position by default, rather than exposing all
logits. `--check-range START:END` selects zero-based prediction positions, as in
the existing BitZ CLI. For prompt P and generated reply R, use P-1:P+R-1.
The full model computation is proved regardless of the selected output positions.
The restored loader supports GPT-2, BERT, and tied-head Qwen2/Qwen3 models.
Untied decoder heads and sliding attention are rejected.

```sh
RAYON_NUM_THREADS=4 cargo run \
  --manifest-path model-specific-proving-akita/Cargo.toml \
  --profile build-fast --features safetensors-weights --bin prove-model -- \
  models/gpt2-tiny 14 17 42
```

On macOS add the `metal` feature and put `--metal` before the model directory
for the historical GPU path. This is explicit so a CPU run never silently
measures Metal kernels.

## Layout

- `src/models/`: model definitions and wiring.
- `src/layers/`: execution and chained proofs of Transformer operations.
- `src/protocol/`: Sumcheck, lookup, range, Top-K and Akita advice opening.
- `src/weights/`: safetensors loading and quantization.
- `tests/`: model composition and rejection tests.

For local builds, `CARGO_TARGET_DIR="$PWD/model-specific-proving/target"` reuses
the existing dependency cache without creating a second target tree. Example:

```sh
CARGO_TARGET_DIR="$PWD/model-specific-proving/target" cargo test \
  --manifest-path model-specific-proving-akita/Cargo.toml --lib --test proofs
```
