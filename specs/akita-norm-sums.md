# Exact internal norms from two small row sums

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-16 |
| Status | proposed |
| PR | — |
| Depends on | [Clamp starts](akita-clamp-starts.md) |
| Supersedes | — |

## Summary

Use two bounded public integers per row and one additional typed product tree to check both internal norms and their residual increments in the 24-slot Maverick experiment.

## Intent

### Goal

Relate the inputs of the attention, router and feed-forward projections to the actual residual stream for the pinned policy. Check the admitted bound of the input to O. Measure the cost on the same H100 workload.

### Invariants

- Derive the exact admitted stream interval and both directions of the two-sum criterion before using modular identities. Use ordinary integer square root and division, including the first layer's distinct exponent.
- Bind the labels and all committed words before the row checks. Authenticate the same clamped a and m used by the projection proof. Keep signed and clipped attention values connected to the existing trace.
- Preserve the original two product trees and the one registered matrix opening. Use Akita for every polynomial commitment. Keep the role order, inactive pair correction, signed addressing and response bound explicit.

### Non-Goals

No claim of the full attention function, a total security level or privacy. The unused positions of the final outgoing residual need no subsequent norm. Keep production code and interfaces unchanged.

## Evaluation

### Acceptance Criteria

- [ ] Prove the interval cover, exact row equations, quotient and residue bounds, admissible state differences and signed packing conditions in Lean. Include negative tests for wraparound and changed labels.
- [ ] Compare against an independent integer implementation on edge rows and both exponents. Verify the host and GPU index layouts, active masks and shifted projections at non-Boolean points.
- [ ] Check all 2,359,296 norm rows in the 24 fixed requests and independently verify their product, matrix, trace and boundary proofs. Check two isolated client bundles with mutations.
- [ ] Report setup, Volume read rate, online phases, peak GPU and host usage and isolated packet bytes. Explain remaining arithmetic and security assumptions.

### Testing Strategy

Use a catalog control and a pinned replay, with direct row checks during capture and a separate CPU reader that receives only the necessary claims. Include repository checks.

### Performance

Test a shortened stored representation or a partitioned first fold if a full second buffer exceeds the GPU limit. Reuse inactive roles and time the work used to build histograms and carry the extra relation.

## Design

### Architecture

Follow [the two-sum question](../research/intents/I0263-norm-sums.md). Provisionally use 228 signed planes per slot and 342 polynomials. Replace the first two state descriptions with short signed digits. Keep one opening of their common trace. Commit the additional table multiplicities in the same source.

### Alternatives Considered

Three independent square and cross sums reveal more labels. Committed root and division digits reduce the disclosure but introduce carry and range checks. Use measured costs to decide on a later comparison.

## Documentation

Describe the admissible domains and challenge order, public inputs, memory changes, reproduction commands and results. State which residual rows can be recovered as integers.

## Execution

Check the range argument and controls. Construct and check the new catalog. Extend the independent reader and the device replay. Recover and verify receipts and compare all phases before choosing the next question.

## References

- [FlashProve model](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#5-the-norm)
- [Earlier norm rows](../research/intents/I0165-norm-rows.md)
- [Residual state links](akita-state-link.md)
