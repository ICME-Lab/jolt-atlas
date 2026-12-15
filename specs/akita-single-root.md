# A single weight root at Maverick scale

| Field | Value |
|---|---|
| Author | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Akita opening chain](akita-qwen-fold.md), [paired MoE](akita-roomy-pair.md) |
| Supersedes | — |

## Summary

[I0001](../research/intents/I0001-goal.md) asks whether all Akita commitments can fit the time and memory of the same integer workload. [I0230](../research/intents/I0230-single-root.md) suggests one point for the non-embedding weights. The [proved indexing and contractions](../research/Akita/SingleRoot.lean) leave two implementation risks. The PCS may expect a different order and its fresh response may cost more than the available time.

## Intent

### Goal

Measure the partial computation and fresh response required by the signed model root, including the parts absent from a projection alone. Use separate controls for exactness, working set and time. The parameter choices below define a provisional experiment.

### Invariants

- One root has 373 polynomials with 30 variables per polynomial. One matrix piece has 1,024 rows. Give each routed projection the same column order as its input. Keep the separate model evaluations until Akita has consumed their partials.
- Map rows and columns to the same public point in registration and opening. Check the full physical output order of the block, basis component and subring coefficient. A changed coordinate or sign must be detectable by reference comparison.
- Fix the partials before computing a response from an independent challenge input. Use one centered digit per coefficient, 31 unit shifts in the subring, negacyclic carry and a signed accumulator that fits [F1568](../research/Akita/SingleRoot.lean). Check the separate response admission interval from the actual catalog. Keep the ordinary verifier and all rejection checks unchanged. Diagnostic independent bytes need not be Fiat–Shamir challenges.
- The reference input may be a deterministic test vector or pinned public weights. Identify each explicitly. Keep raw weights, private user data, credentials and infrastructure identifiers out of the results. Do not modify the Atlas trace, ONNX operations, arithmetic or verification semantics.

### Non-goals

This experiment does not certify security, verify a complete inference request or price every PCS stage. It excludes the separate embedding, the trace, polynomial binding proofs and application transcript from kernel measurements.

## Evaluation

### Acceptance criteria

- [x] Reconstruct the exact validated catalog, account for real and padded weight entries and check every member against the common position map.
- [x] Compare at least one full 2³⁰-coefficient polynomial with the pinned Akita CPU kernels for all its packed partials and all its response entries, including negative and wraparound cases.
- [x] Use the same dimensions on one H100. On the control polynomial compare every extension coordinate and response word by canonical little-endian digests with the host result. Exercise a complete root's work or explicitly report the fraction covered and any repeated data. Separate the linear projection, subsequent column work, fresh response and transfers.
- [x] State what was retained and what had to be regenerated. Distinguish resident allocations and observed peaks from extrapolations. Compare with the fixed [Ω controls](../bench/akita-opening-chain/omega/README.md) without treating individual stages as a request time.

### Testing strategy

Use the external Akita bench workspace at b2a2506e0f3b4f86321106d253c4a8521c434e99, a fresh host process, deterministic controls, changed-input checks and the Lean graph audit. Run the repository workspace tests at final integration. No production op, importer, golden trace or zoo behavior changes.

### Performance

Record the signed input size, point shape, setup boundary, actual number of terms, timers and memory counters. Use the 24 by 1,024 batch interval as a reference. Include new host and device movement whenever measuring from compressed input. Each remote job remains within the approved single H100 budget and automatic deletion limit.

## Design

### Architecture

Place the scripts in `bench/akita-opening-chain/research/single-root`. Use `SignedBlocks`, `SubringCoefficientPackingBatchKernel` and `OpeningBatchKernel` from the pinned Akita tree. Prepare the physical point from the ten row and twenty column variables. Test a direct finite field computation and independent shift accumulation. Price a GPU path on explicit slabs of 1,024 columns. Preserve results in the matching results directory.

### Alternatives considered

[I0229](../research/intents/I0229-bank-points.md) separates smaller matrices by height. It preserves repeated-input sharing at the cost of more points. The one-root alternative accepts some repeated columns and padding. Omitting experts needs both actual support evidence and independent authentication of inactivity.

## Documentation

Record the input construction, reproduce commands, scope and comparison in the bench directory. Record conditions and limitations in the graph.

## Execution

Validate the exact host shape and the complete one-polynomial reference first. Carry deterministic controls to the GPU and test before interpreting the measurements. Follow the limiting resource when selecting the next experiment.

## References

- [Akita field-to-ring reduction](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/field-ring-reduction.md)
- [Akita Fold](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md)
- [FlashProve integer model](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md)
