# Transfer the Q10 causal proof to Maverick

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-16 |
| Status | proposed |
| PR | — |
| Depends on | [Norm sums](akita-norm-sums.md) |
| Supersedes | — |

## Summary

Check the missing causal rule for the 24-request Maverick replay using the existing Q10 attention proofs and the signed trace.

## Intent

### Goal

Determine which Q10 identities survive a change in head sharing, quantization and packing. Require an isolated client to check its own causal output against the same trace used by the model opening.

### Invariants

- Use the pinned reference scales, exact integer products, exponential and rounding. Ties can use any maximizing causal index. Cover every legal pair.
- Bind all addresses, weights, residuals, carries, multiplicities and table semantics before the corresponding challenges. Check both occurrences of each shared value.
- Preserve the earlier projections, adjacent states, counts, answer and independent request checks. Every PCS is Akita. No trusted virtual projection or unbound maximum is permitted.

### Non-Goals

No production edits, alternate model, privacy claim, final Fiat–Shamir bound or assertion of speed parity.

## Evaluation

### Acceptance Criteria

- [x] State exactly which Q10 results are reused. Check new integer lifts, coverage, cardinalities and signed response in Lean and inspect axioms.
- [x] Compare direct and transposed sums on both head ratios including tied and repeated maxima, diagonal swaps and changed selections. Check the lookup thresholds and quotient boundaries.
- [x] Verify all 48 layers on the fixed H100 replay. Check all 24 clients independently, including the registered matrix and the full set of signed-source openings. Supply two isolated recipient controls with malformed and inconsistent receipts.
- [x] Measure proof, setup, device and host costs, Volume speed and per-client bytes. Separate disclosure and conditional soundness from inference agreement.

### Testing Strategy

Run host layout and algebra tests before the GPU replay. Build an independent CPU recipient and check the products against selected direct histograms. Retain diagnostics of failed trials and run the repository checks.

### Performance

Use one additional typed product and one shared trace opening per layer. Measure scratch and address widths. Compare to the same replay without the causal rule.

## Design

### Architecture

Follow [I0264](../research/intents/I0264-causal-maverick.md). Adapt the Q10 mirror, weighted slack, grouped score and selected-key arguments in the research bench. Combine the fourth product, two quadratic sums and the two selected-key reductions with the local trace. Keep existing trusted setup rules.

### Alternatives Considered

Public winner lists duplicate a stage already removed in Q10. A late fraction argument can remove a weight source at the price of further adaptive checks. Compare those costs if the extra signed planes dominate.

## Documentation

Record equations, type order, challenge order, trusted inputs, schedules, commands, measurements and remaining assumptions.

## Execution

Establish the field and integer conditions. Check both sharing ratios and the extended catalog. Implement and verify the new local and device reductions. Reassess the next experiment against I0001.

## References

- [Integer model](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#6-attention)
- [Q10 causal experiment](../bench/akita-opening-chain/research/causal/README.md)
- [Attention segment](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md)
