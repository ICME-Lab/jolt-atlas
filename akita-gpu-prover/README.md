# Akita GPU prover

An independent Metal arithmetic implementation for the Akita prover. All Rust
implementation is in `src/lib.rs`; kernels are in `src/prover.metal` and tests
are in `tests/gpu.rs`. Neither existing model-specific proving crate is used.
Jolt provides field arithmetic, the Metal runtime and Sumcheck/transcript
protocol primitives. There is no CPU proving fallback.

## Implemented

- Fixed-point GPU projections, plain/gated MLP execution and their reverse
  arithmetic reductions. Exact SIMD-group matrix multiplication reconstructs
  into signed 128-bit integers before rescaling.
- Compact one-hot range witnesses and randomized reconstruction, row-sum,
  Booleanity and partial-nibble constraints, still awaiting PCS authentication.
- Batched inner and outer Ajtai stages with native-order digit decomposition
  in one command buffer.
- GPU-owned columns: fields, packed signed digits, K=16 one-hot addresses and
  factored equality polynomials. One-hot addresses occupy one byte per row.
- GPU Sumcheck over sums of products of up to five factors, including direct
  evaluation from compact inputs through the first four binding rounds. Pending
  folds and next-round polynomial accumulation share one shader pass.
- Normalized equality-factored Sumcheck without division by equality factors.
  Akita protocol compatibility is exercised by test-only adapters and the
  unmodified Akita Sumcheck verifier; production has no Akita crate dependency.
- An optional exact Gram calculation serving up to three quadratic rounds.
  Direct and Gram paths produce the same round messages. This is an arithmetic
  facility, not a measured claim that Gram is faster on Metal.
- Balanced digit decomposition and recomposition entirely on GPU. A nonzero
  terminal carry is an error. Range images share the compact digit buffer.
- Exact signed-digit Ajtai inner commitments in `F[X]/(X^D+1)`, using six
  small-prime negacyclic NTTs and centered CRT reconstruction. Public matrix
  transforms are reusable. The admitted dimensions bound reconstruction error
  to zero, rather than treating residues as an approximation.
- Device-side linear combinations and exact norms of packed signed digits.
- Exact centered-response integer norms with overflow rejection, without
  reducing the norm modulo the field. One-hot sources also feed the NTT inner
  commitment directly. GPU-generated digits can feed a subsequent commitment.
- Assembly of scheduled digit intervals into the next GPU source, including
  unaligned boundaries and zero padding, without a host witness readback.

The field is Akita's `Prime128OffsetA7F7`, not FP119. Sumcheck binds low index
bits first. Index order must be connected explicitly to the Akita opening
layout, rather than inferred from a model's tensor convention.

## Incomplete integration

**This crate does not yet produce a complete Akita PCS opening or a model proof.**
An inner Ajtai commitment is only one component of Akita. A successful standalone
Sumcheck also does not authenticate its terminal evaluations against a PCS.
The remaining integration is:

- Catalog/setup-derived commitment geometry and source-opening preparation.
- Recursive response construction, scheduled norm-cap admission, the complete
  native witness layout and its authenticated GPU-to-GPU successor handoff.
- Native Akita Stage 1/2/3 plans and transcript sequencing, using the GPU
  arithmetic instead of CPU private-witness kernels.
- Terminal proof encoding and acceptance by the unmodified Akita verifier.
- Transformer normalization, Attention, authenticated lookup arguments, full
  model proof/verification orchestration and their native Akita openings.

The historical K=16 `(8, 2)` schedule is the integration target described in
`DESIGN.md`; it is not yet selected by an executable full-prover entry point.
Zero knowledge and performance improvements are not claimed.

## Tests

```sh
CARGO_TARGET_DIR="$PWD/model-specific-proving/target" cargo nextest run \
  --offline --manifest-path akita-gpu-prover/Cargo.toml --workspace --test-threads 1
```

On macOS this exercises the actual Metal device. Sumcheck messages are replayed
with Jolt's CPU verifier and their final claims are checked against independent
CPU polynomial evaluations. CRT/NTT results are compared with independent exact
negacyclic convolutions, including negative coefficients. Tests also cover
compact inputs, virtual range images, balanced-digit overflow and false sums.
Non-macOS targets have no GPU tests and cannot construct a working `Gpu`.

Component results and their limits are recorded in [BENCHMARKS.md](BENCHMARKS.md).
FlashProve source references and differences are recorded in [DESIGN.md](DESIGN.md).
