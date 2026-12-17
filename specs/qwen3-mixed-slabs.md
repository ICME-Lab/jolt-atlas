# Pack the range and mixed occurrence descents

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-18 |
| Status | analyzed |
| PR | |
| Depends on | [Hidden stride](qwen3-hidden-stride.md) |
| Supersedes | — |

## Summary

On the full Q10 history the range and occurrence descents alone send 269248 bytes per lane. The recent device implementation has room for larger workspaces. Revisit whether sacrificing memory to share the terminal points is useful at the same inference and proof boundary.

## Intent

### Goal

Stage cap pairs (29,27) and (30,28) as families p and q. Check their bytes, conditional charges, GPU time, memory reservation and reader time against family o under the same conditions.

### Invariants

- Keep the complete Q10 once24 statement, admission limits, three Akita sources, direction and comparison rules, all model inputs, each prediction and the stop check. Preserve the strict and evaluation-only verification profiles. This standalone change has no effect on the atlas-trace contract, ONNX operators or the operator surface.
- Hold the public prefix and all committed input data fixed except the domains. Require nonzero range poles and preserve the dummy counts. Require each fraction denominator nonzero. Keep actual site labels on every fully addressed unit. Use the actual slab point, including high coordinates. Bind both terminal claims before drawing their coefficients.
- Preserve separate hash domains for each family and schedule. The GPU continues all inference, proof, transcript and framing work. The host handles setup, transfers and graph submissions and waits.
- Bound device indexing, workspace sizes and reader shapes explicitly. Preserve the direct, retained, compact, canonical and separate test paths.

### Non-Goals

No change to the model, registration format, proof assumptions, native openings, other studies or release default. No claim of end-to-end security or speed on other devices.

## Evaluation

### Acceptance Criteria

- [ ] Check the Lean alignment, masking, terminal, byte and workspace results. Reconcile all occupied intervals, slab labels and forecast sizes over seven padded heights.
- [ ] Test the two independent readers including diagonal factorization, short tails and the nonzero-pole guard. Run rustfmt, warning-denied Clippy and nextest on each stage. Reproduce the materialized stage from patches.
- [ ] In a guarded H100 lease compare both vector orders and original and paired profiles. Cover the same 18 reference histories at all heights with strict mismatches, invalid requests and cross-domain tests. Include freshly generated changes of a range pad, an occurrence in each segment family, a vacant site and a high label. Preserve alternative paths on short shapes and compare their digests.
- [ ] Check all shared prefix bytes, application phase sizes, reader predictions, policy decisions, native deltas and challenge tapes. Report conditional peak and sum charges and unresolved assumptions.
- [ ] Compare launch-to-completion time, peak reservation, preparation and reader costs. Retain a locally reproducible kit for each accepted variant. Run the existing workspace fmt, Clippy and nextest jobs separately for integration.

### Testing Strategy

Use the [forecast](../bench/akita-opening-chain/results/qwen3-row-cost/slab-forecast.csv) and the reference digests from run 83. Build the two CUDA paths and the inconsistency executable independently of the matched control. Keep the armed twenty-minute limit and automated idle cleanup on the mounted 50 GB volume. Reject a failed cost or identity check before launch. A slowdown or a larger reservation is a result.

### Performance

Keep the fixed 24-token prompt and all 1001 supplied predictions for the primary control. Include both transfers. Exclude registration, preparation, capture, file operations and optional transport. Discard the first two replays in each vector block and use at least five samples per family across opposite orders. Record other shapes separately. Measure verification on the same three-worker reader after registration.

## Design

### Architecture

Stage packed then joined after stride under bench/akita-opening-chain/research/qwen3-row-cost. Set the range group by its public cap. For a 1024-source padded request the last 64 planes have already been zeroed. In src/ranges.rs keep the old count mass and multiply the table side by the pole raised to 64·2²⁰, checking nonzero first. The empty final columns have zero terminal read. Widen the retained heap count in device/sumcheck.cuh and budget the maximum disjoint workspace in device/main.cu.

In device/lookup.cuh concatenate Gate, triangle and diagonal units in descending dyadic width. Cut at the occurrence cap and round the last remainder up. Fill padding with a zero key and weight. Descend once per slab. Use one coefficient pair after the dictionary check for the key and weight of each slab. In device/moments.cuh use the within-slab unit index for equality weights and the global call index for logical outputs. In src/joint.rs independently reconstruct the intervals and reduce each endpoint exactly once. Factor diagonal labels into nine low bits and the fixed high block. Keep the original reflected triangle.

### Alternatives Considered

Expanding each kind separately leaves a tiny isolated diagonal tree. Recounting the last 64 range planes increases contention on zero, changes the early histogram and complicates the comparison. Reusing unshifted high labels would read a different terminal. Smaller caps remain a useful alternative on constrained hardware.

## Documentation

Record all controls, measured and projected bytes, performance, domain choices, source and kit verification, and the effect on memory. Keep failed checks and fixes separate from measurements.

## Execution

Check the formulas and data first. Build both stages, measure all arms together, verify all histories independently, then extract and check the retained packets. Do not include model weights or credentials.

## References

See [the design question](../research/intents/I0638-mixed-slabs.md), [the proof](../research/Akita/MixedSlabs.lean), [the previous control](../research/observations/O0345-hidden-stride.md) and [the earlier slab study](../research/intents/I0573-product-slabs.md).
