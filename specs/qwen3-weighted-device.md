# Send weighted device rounds directly

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-18 |
| Status | analyzed |
| PR | |
| Depends on | [Mixed slabs](qwen3-mixed-slabs.md) |
| Supersedes | — |

## Summary

The CUDA kernels for product trees already accumulate an endpoint and a curvature. The device currently reconstructs a second endpoint and the equality prefix to send a cubic. Apply the earlier weighted sumcheck on this path and test an inversion-free representation.

## Intent

### Goal

Deliver a separately identified standalone research family with the same Q10 once24 statements as the joined implementation. Compare the actual bytes, draw schedule, conditional application error, prover cost and reader time.

### Invariants

- Retain all registration, policy, padding, commitment, range and meaning checks. Use the existing public roots. Separate domains at every header and transcript stage. Keep all proving and transcript work on the GPU after registration and graph capture. Retain both orderings of the main comparison and every supported mode.
- Check the complete inherited endpoints, including the odd and even count roots, mixed numerator and denominator and terminal projection constant. Use a nonzero homogeneous scale. The zero-coordinate branch is deterministic. Apply the public variance exactly where a word fold still contains two shifts.
- Keep the independent reader separate from the generic host author. No changes to ONNX, atlas-trace, kernel ABI in the workspace or the operator surface.

### Non-Goals

No hiding or end-to-end security claims, registration changes, transformed inference, regeneration policy, release selection or CPU speed target.

## Evaluation

### Acceptance Criteria

- [ ] Prove homogeneous updates, local degree, terminal scale, variance and wire counts in Lean. Test against direct arithmetic and forecast every measured layout before changing the producer.
- [ ] Rebuild from patches and test the reader with formatting, warning-denied Clippy and nextest. Include x=0, x=1, a vanished old prefix and a full vector of count roots.
- [ ] Use a guarded H100 with the cached model and compare against the unchanged joined control. Verify deterministic variants, valid and invalid tapes, strict disagreement, regenerated inconsistent messages and incompatible domains. Reconcile the exact draw tapes, conditional charges and all application lengths.
- [ ] Rebuild the local example with its three profiles and check all digests, reference outputs and extracted packets.

### Testing Strategy

Compare archived input and control packet hashes. Use a separate instrumented executable only for deliberate mismatches. Check each original request across the seven padded heights. Preserve raw results, validation outcomes, forecasts and the staged source.

### Performance

Report complete warm vector medians with the same setup and memory boundary. Measure original and paired schedules separately. Distinguish cold build and graph preparation, the independent host reader and any optional transport cost. A favorable GPU result is an experimental question.

## Design

### Architecture

Stage the new family after joined. In device/sumcheck.cuh emit the curvature on each first round, then the selected endpoint and curvature on subsequent rounds. Combine the stored word factors directly at the pole boundary. Keep the child draw after sending the terminal pair. Update device and reader magic, roots, step, bulk and transcript labels. Use a device-only path in src/gkr.rs and preserve the generic suffix used by the CUDA host adapter. Reduce count roots with a split on the low coordinate and use both scalar or fraction endpoints on all later layers. Reprice only the changed tree messages and charges.

### Alternatives Considered

The explicit difference used by the previous weighted implementation would need a third product or reconstruction on the fused path. A divided claim on the reader is avoidable with homogeneous coordinates. Retaining the old final pole round would require restoring an already known difference and sampling an extra coordinate.

## Documentation

Keep the graph, reproducible commands, reader instructions, source identity, data and conditions with the experiment.

## Execution

Establish the formulas first, build the reader and local controls, measure on the GPU, validate all packets and check the extracted example.

## References

See [I0639](../research/intents/I0639-weighted-device.md), [the earlier implementation](../research/observations/O0018-weighted-tree.md), [normalized carry](../research/Akita/FoldCarry.lean) and [the centered endpoints](../research/Akita/PoleAxis.lean).
