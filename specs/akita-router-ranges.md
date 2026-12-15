# Checking Maverick routing inside the existing layer proofs

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Last decision](akita-last-decision.md) |
| Supersedes | — |

## Summary

Use the 17-bit occurrence and count products and the existing packed trace to check expert selection and input scaling on all 24 routed layers.

## Intent

### Goal

Prove the reference route for every time and slot, conditional on the bounded normalized input and the same registered projection checks. Measure the cost of reusing padding and disclosing the winning score.

### Invariants

- Reuse the committed wide router, address bits, normalized input and selected input of the model equations. Enforce the signed high quotient, low three bits, clamp, smallest maximizing address, selected score equality, pinned sigmoid table and signed rounded input.
- Bind scores and trace commitments before drawing either pole. Keep the paired exponent sums, product domain, ordinary projection expression, count proof, one model opening and 48 trace proofs. Validate physical and logical orders and their different live masks.
- Use five additional terminal reads and no additional PCS. Bind all repeated reads on the same coefficients. Keep the feature degree at most three and time degree at most ten.
- Account separately for the cost of the score disclosures, proof bytes and peak resources. Keep the existing lifecycle limits.

### Non-Goals

Proving m comes from the correct normalized state, other missing inference equations, a privacy guarantee, a full soundness bound and changing production ONNX are outside this experiment.

## Evaluation

### Acceptance Criteria

- [ ] Prove the integer lift, saturated clamp, first maximum, scaled rounding and padding substitution in Lean. Exercise both clipped tails, the full defined domain and narrower reference boundary, ties, nonbinary selectors, wrong scale, wrong high words and off-by-one changes.
- [ ] Independently check key layout and masses, partial masks, five extra terminal coefficients, the correction sign and extension evaluations. Reject invalid score changes and winner gaps. Validate the public scale table against the pinned reference.
- [ ] Verify 589,824 selections, the corresponding selected inputs, the same 24 predictions, all count comparisons and both original proof families. Verify independently for clients 0 and 23. Report any difference in prior control assumptions.
- [ ] Account for source load, setup, online work, live and reserved memory and recipient bytes. Identify remaining trust assumptions.

### Testing Strategy

Use CPU controls, an independent checker and the same fixed 24 requests on one guarded H100. Retain a reproducible archive and complete the repository checks.

### Performance

Keep the original 215-polynomial catalog and 1,152 trace reductions. Compare the wall interval against the last-decision replay. The platform and single runs can vary.

## Design

### Architecture

Work in `bench/akita-opening-chain/research/router-ranges`. Use the [eight router keys and ten selected-input planes](../research/intents/I0258-router-ranges.md). Reuse the former dummy lifts. Keep model addressing unchanged. Include the local equations in the existing trace mixture. Use individual public winning scores and the prior application and proof checks.

### Alternatives Considered

Explicit bit decompositions add planes. Sending all raw logits costs much more per recipient. A fresh lookup table commitment adds its own proof and challenge order.

## Documentation

Give the new order, integer checks, wire layout, reproduction instructions and limits. Keep measurements in the exploration graph.

## Execution

Validate the mathematical and host controls first. Integrate the worker and reader, verify the resulting proofs and compare with the prior run.

## References

- [Reference router](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#7-feed-forward)
- [Complementary lifts](../research/intents/I0250-complementary-lifts.md)
- [Packed trace](../research/intents/I0254-packed-trace.md)
