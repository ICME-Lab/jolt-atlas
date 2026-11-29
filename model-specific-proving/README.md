# Proving Transformer inference

A Transformer model can be proven directly from its structure. Each layer
combines a small set of operations, including attention, an MLP, and
normalization. This crate implements proofs for those operations and defines
how to combine them for each supported model. The goal is to reduce the amount
of code needed to implement and maintain Transformer proofs.

## What the ONNX graph adds

ONNX represents many kinds of computation. An export can break a Transformer
block into numerous general-purpose tensor operations and include bookkeeping
for tensor shapes, batching, and layouts. A graph can calculate shapes with
ONNX operators and use `Concat` and `Slice` to assemble or select parts of
batched tensors. Much of this bookkeeping follows from public dimensions.
Removing it from a general graph requires the importer to trace how those
values are computed and used. Any of these operations that make it into the
proof flow require operator support that has to be written and maintained.

Rotary position embeddings (RoPE) illustrate the cost. The ONNX proof path
supports general `Sin` and `Cos` operations. For RoPE, their values are fixed
by the model configuration, position, and channel. The prover and verifier
can precompute a public table, index it directly, and check the rotation with
those coefficients. Recognizing this pattern in a general ONNX graph would
require a separate transformation.

Token embeddings have a similar cost. The ONNX proof path handles embedding
reads with the general `Gather` relation and commits to one-hot read
addresses. When both parties have the public embedding table and the token
IDs are public, they can read the same rows directly. This removes the
`Gather` proof and its read-address commitments.

## How the model is proven directly

This crate implements proofs for the following model components:

- **Attention** computes query, key, and value projections, applies the model's
  attention mask, and combines the values using the attention weights.
- **MLP** applies linear projections and an activation. Gated MLPs also
  multiply the activated values by a second projection.
- **Normalization** supports LayerNorm and RMSNorm.
- **Softmax** converts attention scores into weights.
- **Activation functions** include GELU and SiLU.
- **Residual addition** adds a block's output to its input.

Each supported model specifies in Rust how these components are connected and
repeated. Public tensor shapes follow from the model configuration and input
sizes. The crate reads model weights from safetensors.

Those components share three kinds of checks:

- **Sumcheck for arithmetic.** It checks matrix and elementwise products,
  normalization, and the arithmetic of fixed-point rescaling.
- **Public table lookups.** They check activation corrections for GELU and SiLU
  and the table values used by Softmax.
- **Bit and range checks.** They enforce Boolean and one-hot constraints and
  bound integer values such as fixed-point remainders.

The model's structure fixes where evaluation claims go. Each component returns
its claims as Rust values, and the model passes them directly to the proofs
that consume them. Rust checks the types and arity at each call. The ONNX path
routes claims through a runtime accumulator and checks for missing or unused
claims at runtime. The direct proof chains Sumchecks through their evaluation
claims. For each four-layer window, the prover batches the PCS opening
requests for witness data such as remainders and one-hot vectors.

## Implementation size

The crate has about 6,100 lines of Rust source excluding tests and vendored dependencies, including
model execution, model definitions, and proof generation and verification.
The existing Atlas codebase has about 84,000 lines of
Rust across its broader ONNX pipeline and supporting code. The direct approach
concentrates Transformer proof maintenance in the shared components. Adding a
model built from those components mainly requires defining how its layers fit
together.

## Proving with BitZ

This crate requires Apple Silicon and the Xcode Metal toolchain. It uses Metal
for the first two BitZ GKR leaf rounds on large groups. The
`safetensors-weights` feature reads `config.json` and a single
`model.safetensors` file containing F32, F16, or BF16 weights.

```sh
cargo run --release --manifest-path model-specific-proving/Cargo.toml \
  --features safetensors-weights --bin prove-model -- \
  models/gpt2-tiny 14 --check-range 0:1 17 42
```

For a decoder, specify the prediction positions with `--check-range R:E`.
Positions are zero-based, R is included, and E is excluded. Require
0 ≤ R < E ≤ N, where N is the input length. At each selected position t,
the proof checks that the following token is the greedy choice. Equal scores
choose the smallest token ID.

For P prompt tokens followed by R stored completion tokens, use the range
P-1:P+R-1. For example, 10 prompt tokens and 5 completion tokens use
`--check-range 9:14`. The completion must follow the integer model's greedy
choices, or proving fails. The CLI prints JSON `null` when all checked tokens
come from the supplied sequence.

To prove the next token after a prompt of N tokens, use N-1:N; a 10-token
prompt uses `--check-range 9:10`. The prover selects that next token and the
CLI prints its ID. A range ending at N can check a stored completion and
the next token together.

The score is the exact integer dot product of the final normalized state and
the output weight row, before rescaling. The public input binds the stored
reply tokens; the transcript binds the checked range and the next token,
when present. A nonnegative margin against every vocabulary entry proves
the greedy choice and the tie rule.

Vocabulary comparisons are recorded in tiles of at most 32 positions by
16,384 entries. Each tile has one packed margin column. Full logits are
computed per tile and discarded after packing. A single Sumcheck batches
the margin evaluations at a shared row/vocabulary point and returns one
evaluation claim on the final normalized hidden state. That claim continues
through the model's existing Sumcheck chain.

For an encoder, omit `--check-range`; the CLI returns the output tensor.
`Model::prove_greedy_to` and `Model::prove_to` write proofs to an empty,
seekable file. Use `Model::verify_greedy_from` or `Model::verify_from` with the
same inputs, checked range, and public output. Decoder output is an optional
next-token ID; completion tokens are already in the public input. The prover
stores large layer traces and packed witness columns in temporary files.
Both sides handle the BitZ proofs one group at a time. Provision disk space
for the temporary data and the proof.

## Performance as prompt and reply lengths change

Let P be the prompt length, R the number of checked reply tokens, and N=P+R
the total input length. The proving time includes Trace and proof generation.
Model loading and preprocessing are timed separately, as is verification.

For Qwen3-0.6B with 28 layers on an M3 Pro using 11 Rayon threads,
FP119 and 512 PCS rows, the measurements give the following provisional model.
Each baseline proves the complete model with one checked reply token.

| Total tokens N | Baseline seconds B_N | Baseline tokens/s | Extra seconds per reply c_N |
|---:|---:|---:|---:|
| 128 | 36.29 | 3.53 | 0.0268 |
| 256 | 60.17 | 4.25 | 0.0264 |
| 512 | 124.06 | 4.13 | 0.0263 |
| 1024 | 291.69 | 3.51 | 0.0258 |
| 2048 | 777.51 | 2.63 | 0.0255 |

For a measured power-of-two N and prompt length P, set R=N-P.

```text
estimated_seconds = B_N + c_N * (R - 1)
estimated_tokens_per_second = N / estimated_seconds
```

The baseline includes Trace, proof generation and proof writing. Loading,
setup and verification are excluded. Baselines are end-to-end measurements.
The reply coefficients come from isolated output-head measurements at
R=4, N/8 and N/2. Their addition to full-model time is an estimate. A later end-to-end
measurement with a 492-token prompt and 512 generated tokens, padded to
1,024 positions, took 307.37 seconds (3.33 padded tokens/s), versus a
304.87-second estimate for P=512 and R=512. This is a different input and
prompt length, so it is a workload check rather than an isolated validation
of the reply coefficient. See [the benchmark report](../benches.md) for
measured times, memory, storage, proof sizes, and comparison conditions.
Each measurement was run once. Do not extrapolate the table to unmeasured
total lengths.

For N=1024 and P=512, the estimate is 304.87 seconds, or 3.36 tokens/s.
These are proof-throughput figures for a supplied token sequence, not
language-model generation or decode throughput. See `PERFORMANCE.md` for
raw measurements and fitting errors.

## Source layout

- `models/` holds the shared execution and proof flow in `mod.rs` and the
  GPT-2, BERT, Qwen2, and Qwen3 definitions in their named files. These definitions
  select normalization, attention masks, gated MLPs, head normalization, and
  checkpoint weight names. Checkpoint loading and model construction also live
  in `models/mod.rs`.
- `ops/` holds each operation's execution and proof together, including
  Attention, MLP, normalization, Softmax, greedy output, and Metal projection.
- `protocols/` holds Sumcheck, lookup, witness storage, BitZ commitments and
  openings, transcripts, and proof archives.
- `protocols/field.rs` and `protocols/polynomial.rs` hold finite-field
  arithmetic, padded tensor shapes, and multilinear evaluation. Integer dot
  products live with projection in `ops/projection.rs`.
