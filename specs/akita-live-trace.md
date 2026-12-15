# Per-layer trace openings for the Maverick replay

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Early inputs](akita-early-inputs.md) |
| Supersedes | — |

## Summary

The early inputs and the high corrections still enter the model-opening experiment as trusted values. Measure what it costs to check their relation to a trace committed with Akita before each layer's first lookup challenge.

## Intent

### Goal

Prove that each recipient's high correction and early inputs use the same signed trace as the other projection reads in the layer, with one Akita trace proof shared across the 24 checks.

### Invariants

- Preserve the model registration, arithmetic, tokens, expert ordering, signed ties, combined down rounding, 24 recipients and final model verification of [O0099](../research/observations/O0099-early-inputs.md). Bind each selected layer's commitment to its low-word challenges. Recompute every affected subsequent message.
- Reject source overflow. Encode centered 16-bit limbs. Restrict the public router mask before extension. Read each of the seven dispatch bits at its own Boolean feature row. Multiply the extended bit factors at non-Boolean time. Form the down product from separate up and SiLU values.
- A client checks its own low and projection reductions, high claim, early input scalars, path to every common coin, terminal trace values, shared trace proof and final registered model proof. It needs the same public counts or independently fixed histogram boundaries. Supply the roster, model pin, selected layers, layouts and catalog independently of proof data.
- Verify with the pinned Akita scheme and a separate process. Include the final trace state, point and values in the opening. Preserve exact signed response and partial coordinates.

### Non-Goals

The proof only checks these projection equations against the committed source. Remaining constraints include input and output state links, address bit validity, rounding ranges, nonlinear arithmetic, final prediction, transcript security and privacy. Leave production operators, model import, PCS and inference rules unchanged.

## Evaluation

### Acceptance Criteria

- [ ] Prove the reduction and integer kernel bounds, validate an actual schedule, and test partials, transforms, signed endpoints and opening checks independently.
- [ ] Exercise a dense layer, a rotated routed layer and an unrotated routed layer on the actual requests. Measure the full replay when the measured resource limits allow. Report separately any layers without a trace proof.
- [ ] Verify every measured statement and projection, including both down operands, zero padding, all terminal addresses, tokens and dispatch. Test altered commitment, client, high word, projection, address, path, proof, count and framing.
- [ ] Account for online time, setup, auxiliary controls, retained memory and per-recipient proof sizes. State the assumptions still required to verify the integer output.

### Testing Strategy

Check the Lean statements and dependency edges first. Run independent local algebra and PCS controls, then use the retained network volume and guarded H100. Keep representative public histograms. Repeat the isolated client checks from returned data with a trusted local executable. Run the repository checks at handoff.

### Performance

Use O0099 under the same conditions as the partial comparison. Include each live commitment, opening and earlier or later work in the recorded interval. Report actual measured values separately from planner estimates.

## Design

### Architecture

Use the [packed trace reduction](../research/intents/I0254-packed-trace.md). Pack 16 feature-by-time planes into each physical polynomial and 194 polynomials per layer. Time is shared across all recipients. After ten feature and ten time rounds use a fourteen-round quadratic sumcheck to reconcile the different requested features and plane addresses. Retain all proof records outside the shared model volume.

### Alternatives Considered

Independent per-slot openings repeat setup and recursive work. A direct one-plane-per-polynomial assignment can require several inner digits. Aligned 16-bit storage reuses the model transforms at a shorter block length. A common padded layout costs additional source entries on dense layers.

## Documentation

Record the limb map, live ordering, compile, run and isolated verification steps with the benchmark. Report which data must still be supplied by an independent source.

## Execution

Use the three representative layers to validate the scope and resource requirements of the 48-layer continuation. Stop after collecting the data and retain the automatic 20-minute idle guard.

## References

- [I0254](../research/intents/I0254-packed-trace.md)
- [Akita](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99)
- [Integer model](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md)
