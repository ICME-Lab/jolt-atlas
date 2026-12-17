# Contract the two matrix terminals on the device

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-18 |
| Status | analyzed |
| PR | |
| Depends on | [Weighted device](qwen3-weighted-device.md) |
| Supersedes | — |

## Summary

The standalone Q10 reader already determines the row selectors, shift factors, physical-to-logical corrections and public channels at the two common points. Eliminate the redundant terminal arrays using the earlier deferred sum and the one-factor test.

## Intent

### Goal

Measure whether an eight-round reduction of the 140 private products and a single supplied right value can replace 4950 row and column fields per lane at acceptable GPU and reader cost.

### Invariants

- Keep all inference, prediction, policy, registered integer checks, early and late commitments, matrix corrections and native opening claims. This standalone experiment changes no ONNX operators, atlas-trace semantics or workspace ABI.
- Preserve the row share. Bind the projected right endpoint before drawing its equation coefficient. Bind all physical matrix values before the final residual challenge. Derive the 643 linear terms, 84 Up and 56 Value pair indices independently. Zero-pad both factor arrays. Handle Boolean challenges and a zero right endpoint without division.
- Keep typed family domains, original, vector and paired schedules independent. Use one GPU for the whole token-to-packet path. No recovery through an unverified host reduction or weaker policy.

### Non-Goals

No change in model quality, precision, training, registration or the disclosure of the prefix. Keep the weighted reader available. No assertion about native extraction, global bit levels or GPU efficiency on other devices.

## Evaluation

### Acceptance Criteria

- [ ] Prove the two carry formulas, challenge restrictions, projected tags, late trace check, layout and wire comparison. Check the layout against the existing term and shift definitions.
- [ ] Test the new reader with warning-denied Clippy, rustfmt and nextest. Include padding, zero products and independent term, row and channel challenges.
- [ ] Compare against joined and weighted on one guarded H100. Check actual packet lengths on both lanes for all 18 histories, first and reverse vector blocks, invalid requests, strict-disagreement and freshly regenerated inconsistent packets including the new delayed terms.
- [ ] Reconcile each actual transcript and its changed error ledger. Report observed time, memory, shifts in native length and host checks. Rebuild the archive from the same source tree and verify its examples.

### Testing Strategy

Start from mathematical constraints and exact byte prices. Reconstruct both independent address maps before GPU use. Preserve all profile and domain tests, alternative paths and long examples. Measure after registration and capture, record preparation separately, and keep the native opening inputs distinct from corrected logical values.

### Performance

Use matched vector medians in opposite orders with transfer and device finalization. Compare the original and paired schedules separately and check the three-worker post-registration reader. The new quadratic rounds can increase launch latency even with lower communication.

## Design

### Architecture

Stage family s after weighted under bench/akita-opening-chain/research/qwen3-row-cost. In device/linear.cuh retain the two folded triples only until the next reduction. Map nonlinear entries to a padded 256-axis. Fold it with the existing quadratic operator and send only the right endpoint. Store the tags and final trace multipliers outside the temporary matrix arena. Read final corrected factors from the column table. Use the ordinary physical array for the opening.

In src/matrix.rs independently generate the masks from each descriptor and its public row projection. Separate out the direct Value coefficients and scale them by column equality at the last slot. Use the final independent multiplier after reading all physical values. Keep the old CPU author on its original path.

### Alternatives Considered

A full 1024-axis would cost two extra challenges and need explicit reconstruction of all constant right terms. Sending the delayed Value total would require another field, an independent check and a device reduction. Revealing one aggregated matrix opening would change the native registration.

## Documentation

Record reproducers, results, counterexamples, artifact identities, guard and assumption boundaries in the graph.

## Execution

Verify the formulas, build the staged source and control, measure the matched replays and validate all returned packets. Check the extracted examples and the integration suite before delivery.

## References

See [I0640](../research/intents/I0640-matrix-terminal.md), [the mixed packet](../research/observations/O0346-mixed-slabs.md), [deferred updates](../research/Akita/DeferredUpdates.lean), [the one-factor test](../research/Akita/RoutedFFN.lean) and [the matrix reduction](../research/Akita/TileStars.lean).
