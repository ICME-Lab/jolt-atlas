# Give virtual vocabulary words a wider alphabet

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-18 |
| Status | implemented |
| PR | |
| Depends on | [Gate cover](qwen3-gate-cover.md), [committed counts](qwen3-count-planes.md) |
| Supersedes | — |

## Summary

A sparse list of exceptions to a 16-bit comparison still costs 157898 bytes for a fixed 1001-token reply. It can exceed two million bytes for ordered top twenty. Widen just that virtual word and measure the additional cost of checking two alphabets.

## Intent

### Goal

Stage a Qwen3-0.6B CUDA author and independent Rust verifier in family n. Compare family l against n for the exact same requests, labels and policies. Charge the new proof arithmetic, extra bytes, memory and independent checks.

### Invariants

- Preserve the full Q10 once24 statement, gain, input tokens, order, policy, stop check, registration, all three Akita sources and admission of mismatch reports. Strict verification must continue to reject a mismatch. Keep all existing capacity checks. This standalone comparison leaves the entire atlas-trace contract, ONNX operators and op surface unchanged.
- At public padded height 256 or larger give exactly the 149 vocabulary tiles a low 18-bit word and the same non-base mark across all positions, even at padded zeros. Keep all other words unmarked and 16 bits. Enforce the new norm limit with the actual step, the trusted registration bounds, the signed high byte, all exact negative corrections and the original cutoff floor. Use the previous short equations below 256.
- Bind the full trace and canonical upper counts before both independent product trials. The verifier derives all exponents, slabs, marks, dummy multiplicities and terminal coefficients. It must reject malformed lists, inconsistent claims and bad openings. No inverse of an unchecked factor may enter the new product.
- Use fresh application, vector and paired domains. Keep all inference, proving, transcript, curve, table and framing work on device after preparation. Permit input and output transfer, launch and completion waits on the host.

### Non-Goals

No quantization change, model expansion, data-dependent protocol selector, publication, full security claim, replacement of the current release or change to the other model studies.

## Evaluation

### Acceptance Criteria

- [x] Prove the numerical limits, count composition and translated curve identities in Lean. Check dependencies, builds and axioms. Reconcile all 18 archived histories against the prior step and list controls and predict the size including the extra columns.
- [x] Stage l and n with independent builds. Check signed arithmetic boundaries, short heights, mixed words, marked padding, repeated public highs, empty and full lists, bad order, key, length and mass. Run rustfmt, warning-denied Clippy and staged tests.
- [x] In one guarded H100 lease compare both vector orders, original and pair, all seven padded heights, ordered top twenty, mismatches and short controls. Verify all reports, control digests and cross-domain rejections. Check malformed requests and freshly generated inconsistent certificates for the marked path, including a bad upper or digit and an occurrence inconsistency.
- [x] Check every shared, application and native section against the estimate. Reprice the changed degree, terminal, root vector and bulk transcript frames. State the conditions on any numerical assurance.
- [x] Record preparation, volume reads, peak memory reservation, transfer-inclusive warm proof time, raw bytes and independent reader time with repeat counts. Retain a reproducible kit for the verified new path. A size or timing regression is a valid result.

### Testing Strategy

Keep the old staging chain. Exercise both product rebuild and retained-parent paths and compare accepted proofs. Test public list parsing separately from freshly generated algebraic inconsistencies. Use the fmt, Clippy and workspace nextest jobs in .github/workflows/rust.yml separately, since they do not exercise the standalone device, its readers or the Lean terms. Keep automatic idle deletion, mounted 50 GB volume and cumulative compute and storage budget in force.

### Performance

Use the existing 24-token prompt and 1001 targets. Discard warmups and retain at least five measurements per arm across reversed vector blocks. Record launch-to-completion with both transfers, excluding registration, preparation, graph capture and file I/O. Measure the independent native reader separately with three workers after registration. Report the two-lane price and the difference on the 151-target ordered example. Do not infer timing from list lengths.

## Design

### Architecture

Add a stage after cover in bench/akita-opening-chain/research/qwen3-row-cost. Use device/inference.cuh to select s from 8192 through 2097152 on the existing grid. The coarse norm cap is min(8175, floor((2³²−1−514068800)/s)), with error ceiling at most 16. Retain the unshifted floor and split the displacement by 2¹⁸. In src/trace.rs and src/vocab.rs check the cap independently after reading the step. Bound the physical coefficients before lifting the residual.

In device/advice.cuh and device/core.cuh keep ordinary columns 0–31. Place bit d of wide slab b in column 32+4d+b for d below 24. Bind nine sorted little-endian u32 slots in the upper count section after the root, each key contributing 2²⁴ extra copies, followed by sentinels 2¹⁸. Use two 128-column trials in one 16-level reduction. Derive per-slab exponents and the dummy degree in src/ranges.rs. Adjust the count and occurrence terminals in device/linear.cuh and the reader. Translate both poles for marked positions in device/sumcheck.cuh. Compute the signed product in sufficient width before reducing. Handle blocks that stride across both marks. Check the matching domains and frames in device/transcript.cuh and src/device.rs.

### Alternatives Considered

Two independent tables can require two terminal reductions. Four slabs with 16 digits need unused columns to reach the next power of two. Using the space for eight more digits keeps the same root count and bounds the shared upper list by nine. Counting padded zeros permits the exact same mark on every address of a tile. Keep the old shape rule where 128 columns would not fit.

## Documentation

Link the estimates, model-specific bounds, verification checks, full measurement files and standalone instructions. Distinguish preparation and transfer, proof emission and optional host compression.

## Execution

Check the algebra, then the author and reader, then independent byte and challenge accounting. Build and test locally before starting the guarded comparison. Verify downloaded artifacts, retain reproducible sources and record results. Keep weights and secrets outside Git.

## References

See [mixed words](../research/intents/I0635-merged-words.md), [the offline panel](../research/observations/O0341-wide-words.md), [the control](../research/observations/O0340-gate-cover.md) and [conditional work factors](../research/observations/O0312-work-factor.md).

See [the measured result](../research/observations/O0342-merged-words.md).
