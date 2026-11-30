# Akita GPU prover

An independent Metal implementation of Transformer execution and Akita prover arithmetic. All Rust
implementation is in `src/lib.rs`; kernels are in `src/prover.metal` and tests
are in `tests/`. Neither existing model-specific proving crate is used.
Jolt provides field arithmetic, the Metal runtime and Sumcheck/transcript
protocol primitives. There is no CPU proving fallback.

## Implemented

- Literal Qwen3 execution, including GQA, head normalization, fixed-table RoPE,
  tiled causal Attention, residuals, gated MLPs and final RMSNorm. Attention
  tiles and completed layers are handed to a recorder immediately; the executor
  does not retain all layers or all Attention tiles. Checkpoint loading and a
  model-level proof entry point are not implemented.
- Fixed-point GPU projections, plain/gated MLP execution and their reverse
  arithmetic reductions. Exact SIMD-group matrix multiplication reconstructs
  into signed 128-bit integers before rescaling.
- Integer LayerNorm/RMSNorm and reverse cell/moment relations, with virtual
  broadcasts rather than expanded feature/statistic arrays.
- Exact Softmax execution and mixed output, clamp and minimal-row-shift
  relations. Table membership still needs an authenticated lookup argument.
- Compact one-hot range witnesses and randomized reconstruction, row-sum,
  Booleanity and partial-nibble constraints, still awaiting PCS authentication.
- Both base-field evaluation-trace and native subring coefficient-packing
  opening preparation, including short live blocks and independently scheduled
  opening-ring dimensions. E rows and native digit planes stay on GPU.
- Native subring challenge embedding for Z and T responses. Sparse folding,
  exact integer coefficient/norm checks and digit decomposition execute on GPU.
- Canonical Stage-1 range trees for bases 4, 8, 16, 32 and 64, native message
  ordering and grinding, and fused direct physical-L2/range-leaf Sumcheck.
- Stage-2 fused range-image, linear-relation and negative-binary checks with
  native messages/grinding. Public relation weights still require integration
  with the complete recursive verifier context. Restricted equality weights
  are evaluated analytically; no padded field table is allocated for them.
- Native consistency/A/B/D quotient witnesses. A/B rows reuse cached negative
  images, with the native row signs. Standalone ordinary-product quotients can
  also be computed from cyclic and negacyclic transforms in one command buffer.
- Complete numeric recursive witnesses for final/new groups, including the
  shared D product, F/H bits and all scheduled quotient rows. Live commitment
  and padded Sumcheck views share the same packed allocation. Later reduced
  evaluation folds skip cyclic transforms and quotient storage.
- Direct physical-L2 responses reconstructed from native Z addresses on GPU,
  retaining only their physical field prefix.
- Admission of the historical Jolt K=16 `(8, 2)` catalog, schedule-derived
  recursive witness layouts and seeded public A/B/compression keys.
- Scheduled root and recursive commitments, including A, balanced T digits,
  sliced B and the native negative-binary compression ladder when scheduled.
  Recursive short blocks are zero-extended virtually. Raw later folds do not
  run compression. Compression digits remain bit-packed.
- Batched inner and outer Ajtai stages with native-order digit decomposition
  in one command buffer.
- GPU-owned columns: fields, packed signed digits, K=16 one-hot addresses and
  factored equality polynomials. One-hot addresses occupy one byte per row.
- GPU Sumcheck over sums of products of up to five factors, including direct
  evaluation from compact inputs through the first four binding rounds. Pending
  folds and next-round polynomial accumulation share one shader pass.
- Normalized equality-factored Sumcheck without division by equality factors.
  `ProofProgram` records dependent arithmetic reductions, messages, native
  Keccak transcript, grinding and challenges in GPU order. Model `Sumcheck`
  and `EqSumcheck` relations hand their columns directly to this program.
  Prefix rounds and resident tail rounds execute without a host round trip.
  GPU-generated points can drive tensor contractions and subsequent Sumchecks.
  Tests compare exact proof bytes with the unchanged Akita driver and verifier;
  CPU round controllers exist only in test support.
- Balanced ring-major digit decomposition entirely on GPU. A nonzero terminal
  carry is an error. Range images share the compact digit buffer.
- Exact signed-digit Ajtai inner commitments in `F[X]/(X^D+1)`, using six
  small-prime negacyclic NTTs and centered CRT reconstruction. Public matrix
  transforms are reusable. The admitted dimensions bound reconstruction error
  to zero, rather than treating residues as an approximation.
- Device-side linear combinations and exact norms of packed signed digits.
- Exact centered-response integer norms with overflow rejection, without
  reducing the norm modulo the field. One-hot sources also feed the NTT inner
  commitment directly. GPU-generated digits can feed a subsequent commitment.
- Native per-group Z/E/T preparation for root and recursive final/new groups,
  including shared-point multi-polynomial openings, empty chunks and short final
  blocks. Compact source slices share their allocation. E/T intervals feed
  assembly without concatenation copies; all chunk norms are checked together.
- Assembly of scheduled digit intervals into the next GPU source, including
  unaligned boundaries and zero padding, without a host witness readback. A
  semantic segment may use several contiguous input spans; missing tails and
  writes across segment boundaries are rejected.

The field is Akita's `Prime128OffsetA7F7`, not FP119. Sumcheck binds low index
bits first. Index order must be connected explicitly to the Akita opening
layout, rather than inferred from a model's tensor convention.

## GPU execution boundaries

`ProofProgram::run` submits its recorded work once and reads only the final
status and proof messages. Evaluation points and terminal claims remain GPU
buffers for dependent work. Two folding arenas and a reduction scratch buffer
are shared across all queued Sumchecks instead of allocated per invocation.
`flush` supports a layer/input streaming boundary while preserving the live
GPU sponge. Proof chunks concatenate in order; no flush is required between
rounds or Sumchecks. Callers still determine the native protocol sequence.

The GPU implementation preserves Akita's overwrite-mode Keccak, fixed rejection
tape, compressed coefficients, canonical nonce encoding and native grinding
budget. It does not substitute a cheaper transcript. Degree-priced component
comparisons favor the GPU controller, while the earlier 9-bit stress case favors
the host controller. Neither is a full-model performance result; see
[BENCHMARKS.md](BENCHMARKS.md). This is not a complete GPU model proof.

## Incomplete integration

**This crate does not yet produce a complete Akita PCS opening or a model proof.**
An inner Ajtai commitment is only one component of Akita. A successful standalone
Sumcheck also does not authenticate its terminal evaluations against a PCS.
The remaining integration is:

- Public setup-prefix handling and the full recursive transcript controller,
  including authenticated successor handoff. Numeric final/new-group witnesses
  and the following commitments are constructed, but do not alone authenticate
  a PCS opening.
- Reduced-evaluation Stage-2 weights, full transcript-bound physical-L2
  integration and optional Stage-3 setup accumulation. Quotient-lift packing
  weights now include A/B/D, quotient, F/H and direct-opening/Z contributions;
  their native inputs must still be bound by the complete controller.
- Terminal proof encoding and acceptance by the unmodified Akita verifier.
- Authenticated lookup arguments, full model proof/verification orchestration
  and their native Akita openings. Existing reverse arithmetic kernels alone
  do not close these obligations.

The historical K=16 `(8, 2)` schedule is selected by `AkitaPlan::standard` and
used by `commitment_keys`, `commit_witness` and `relation_plan`. There is not yet an
executable complete-prover entry point.
Zero knowledge and performance improvements are not claimed.

Full-field relation products also run on GPU using 17 balanced byte planes and
shared public transforms. They preserve the CRT bound and do not introduce
commitments to full-field model tensors. This arithmetic does not yet complete
Stage-2 relation-weight compilation or complete PCS verification.

Public quotient-lift weights use factored alpha-power columns and sparse
compression/packing addends. Stage 2 consumes the addends together, without
materializing a full sum of their tables. Public setup projections currently run
on CPU; private witnesses and the Sumchecks stay on GPU. The reduced-evaluation
counterpart and the complete PCS transcript are still unfinished.

## Tests

```sh
CARGO_TARGET_DIR="$PWD/model-specific-proving/target" cargo nextest run \
  --offline --manifest-path akita-gpu-prover/Cargo.toml --workspace --test-threads 1
```

On macOS this exercises the actual Metal device. Sumcheck messages are replayed
with Jolt's CPU verifier and their final claims are checked against independent
CPU polynomial evaluations. CRT/NTT results are compared with independent exact
negacyclic convolutions, including negative coefficients. Tests compile as unit-test modules so the historical CPU controller stays
out of the public API. Tests also cover
compact inputs, virtual range images, balanced-digit overflow and false sums.
Non-macOS targets have no GPU tests and cannot construct a working `Gpu`.

Native Sumcheck prefix rounds fuse reduction, transcript, PoW and challenge
extraction into one endpoint after the polynomial pass. Quadratic compression
avoids computing the omitted coefficient. The GPU-only chain preserves native
proof bytes; paired component measurements reduced quadratic time by 25%.
This is not a whole-model performance claim.

Component results and their limits are recorded in [BENCHMARKS.md](BENCHMARKS.md).
FlashProve source references and differences are recorded in [DESIGN.md](DESIGN.md).

## Public catalog provenance

`parameters/jolt-fp128-onehot-k16-w8r2.aks` is the unchanged public catalog from
`crates/jolt-akita/schedules/` at Jolt revision
`5022101f9a38cff9c9b26289f0c27b124d0602d0`.
SHA-256: `1e957465e0ea5e7f4949f14afab4f3403500d81a1c1c3ea5a01a593928640ac3`.
It is admitted by `TrustedScheduleCatalog` with the matching configuration
family, security policy and chunking. It is not the smaller Akita test-fixture
catalog and is never silently replaced with a fallback schedule.
