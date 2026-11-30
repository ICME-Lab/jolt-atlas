# Akita GPU prover

Independent, GPU-resident rewrite of model execution, reverse proof reductions
and Akita PCS. Production has **no external Rust crate dependencies**. Metal is
accessed through macOS system frameworks. The seven approved Akita crates are
used only as test references.

The previous implementation was deleted in `9ba89bca7`. Its source is preserved
on `codex/akita-before-resident-rewrite-20261130` at `213e85363`. No source from
that implementation, Jolt, Akita or FlashProve is copied into this replacement.
FlashProve is the execution reference; Akita's protocol equations and transcript
specification remain the PCS requirements.

## Implemented

- Exact field arithmetic over Akita's original 128-bit prime, integer projections,
  RMSNorm/LayerNorm, plain/gated MLP, GQA, fixed-table RoPE and tiled Softmax/PV.
- A literal Qwen3 decoder-body composition, including embeddings, per-head Q/K
  normalization, residuals and final normalization. This is execution only;
  it does not yet prove the model or perform output-head selection.
- GPU-resident transcript absorption, native bounded PoW and field challenge
  sampling. Quadratic Sumcheck messages, challenges and claims stay on device.
  The final eight quadratic rounds share one threadgroup dispatch. Normalized
  equality-factored polynomial Sumcheck supports degrees 1–4 with split equality
  tables; basis-4/8 digit-range leaves return the virtual range-image claim.
- Reverse fixed-point projection reduces output claims to input, public-weight
  and remainder evaluations. Two projections chain in a single GPU submission,
  with no hidden-state commitment or host readback between them. Padding of
  matrix axes is virtual rather than a full padded field allocation.
- SHAKE256PagedV1 public setup and a two-tier root commitment with sliced outer
  matrices and both q128 compression maps. Supported K16 profiles come from
  the checked-in catalog and must fit the Metal buffer and index limits.
- The fused cubic Stage-2 Sumcheck takes precomputed relation weights and checks
  the range-image tie and the compression-digit restrictions. It returns the
  witness evaluation needed by the successor opening.
- Explicit streaming windows with deferred allocation retirement. Only
  `Program::flush` submits and waits; private values are not read unless the
  caller explicitly requests them. Transcript state survives a window.

All Rust belongs in `src/lib.rs`, Metal in `src/prover.metal`, tests in `tests/`.
Tests compare integer execution to independent reference calculations and
transcript/setup bytes to the approved Akita test interfaces.

## Still required

Full recursive schedule handling, fold responses and quotient relations,
construction of the Stage-2 relation weights, orchestration of the Sumcheck
stages, and terminal checks; reverse MLP/normalization/attention relations, authenticated
lookup/range claims,
output selection, checkpoint loading, proof serialization and an independent
full verifier. There is no complete model prover or complete PCS yet.

[BENCHMARKS.md](BENCHMARKS.md) distinguishes replacement component timings from
historical measurements. They do not establish whole-model proof performance.
The prior 1–3 hour estimate for 1,024 tokens was withdrawn because it repeatedly
charged singleton recursive overhead instead of using actual grouped schedules.
