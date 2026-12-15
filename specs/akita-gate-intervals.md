# Wide SiLU gates from one public table

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [State connections](akita-state-link.md) |
| Supersedes | — |

## Summary

Use an affine description of both saturated tails of the fixed Maverick gate. Check each hidden unit with one triple and two scalar lookups. Keep the state links, selected input and selected down product in the same trace.

## Intent

### Goal

Account for the reference wide gate, its clamped SiLU value and the bounded rounded up value at every hidden unit on all 24 requests. State the exact upstream bounds still required to lift the model equations to integer roundings.

### Invariants

- Use the 23-bit gate domain including both extremes and the admitted implementation range for up. Different encodings of one gate must give the same output. Keep the public table fixed. Columns for the type and each tuple component have independent weights.
- Commit the trace and all count digits before the tag weights and either product pole. Require both products, bitness, total mass, the folded public table and the actual terminal linear form. Preserve the ordinary occurrence and count proofs.
- Fold B and T separately. Check the gate product before interpolation and at the same terminal points as the other trace constraints. Use the very same s and u in the down product. Use Akita with explicit signed widths, adequate response capacity and widened addressing.
- Keep request and embedding pins separate from messages. Count the impact on every recipient and all setup costs. Retain automatic Pod stop, an independent 20-minute idle expiry and the existing cumulative allowance including storage.

### Non-Goals

This experiment leaves internal normalization, attention, full signed range propagation, overall transcript security and privacy open. There are no changes to the ONNX prover.

## Evaluation

### Acceptance Criteria

- [ ] Establish coverage, validity of every representation, the integer lift, and the specific polynomial tests in Lean. Check every gate against the reference semantics including both high-clamp plateaus and the full up range.
- [ ] Check address order, Boolean and off-cube evaluations, the two independent counts and their projections. Reject altered keys, unbounded scalars, swapped roles, invalid representations and changed commitments. Verify a queued sparse control for the real catalog.
- [ ] On the fixed run, match every prediction, route, gate and up output and verify all occurrence, table, trace, embedding and matrix claims. Test two independent receivers without peer requests.
- [ ] Measure the device and host high water marks, online and setup times, verification data and communication. Separate the costs that changed from run-to-run variation. Describe the remaining assumptions.

### Testing Strategy

Use the pinned public tables and direct enumeration for the arithmetic. Include independent host tests, a real replay with measurements, the CPU reader and repository checks.

### Performance

Measure the extra occurrence and trace work explicitly. Reuse the product workspace. Drop dead inference scratch before the delayed trace reduction.

## Design

### Architecture

The [interval question](../research/intents/I0261-gate-intervals.md) describes the arithmetic. The study goes in `bench/akita-opening-chain/research/gate-intervals`. Start with 267 signed polynomials for both the trace and the embedding. The 48 new roles each contain 2²⁰ cells. Use a separate pair of product evaluations, binary counts and a single trace opening per layer.

### Alternatives Considered

A table of all 2²³ wide keys would multiply the histogram size. Direct high and low byte constraints use more occurrence roles. Enlarging the prior tree would alter both the lift schedule and the model correction. Compare these alternatives on proof generation and verification if the second tree dominates.

## Documentation

Record the table order, equality weights, challenge schedule, controls, public inputs, exact sizes and commands.

## Execution

Verify the affine intervals, sizes and field constraints. Check the catalog and control proofs. Assemble and test the prover and reader. Run the fixed replay, measure the result and record which assumptions remain.

## References

- [FlashProve feed-forward arithmetic](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#7-feed-forward)
- [Binary multiplicities](../research/intents/I0256-binary-trace.md)
- [Earlier gate projections](../research/intents/I0191-gate-projection.md)
