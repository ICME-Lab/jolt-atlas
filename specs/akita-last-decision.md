# Checking the Maverick vocabulary decision in the last trace

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Binary counts](akita-binary-trace.md) |
| Supersedes | — |

## Summary

The two remaining externally trusted trace scalars after the 48 layer checks are the projected head result and input. Check both against one committed signed input and a first-maximum certificate.

## Intent

### Goal

In the fixed 24-slot Maverick replay check the public final ID against the committed bounded head input and registered vocabulary matrix. Leave no separately trusted projection values.

### Invariants

- Use the exact 202,048 unrounded integer logits, the earliest maximizing ID and the 5,120-entry signed clamp. Check the winner value in the public envelope. Exclude its gap at that row. Enforce strict inequality only at earlier IDs.
- Commit ten additional planes in the last live group before its lookup poles. Bind the token and score before drawing the head weights. Bind the completed head history to the final trace mixture. Enforce bitness separately from the two linear reads.
- Retain both product comparisons and all 48 trace openings and one model opening. No trusted count, score or input projection. Keep the catalog, registration, request order and public token as external statement data.
- Keep earlier local equations, inference arithmetic and expert selection unchanged. Charge all work, including unused capacity on earlier layers.

### Non-Goals

The head input's connection to the correct last normalized state, transition equations, privacy and full transcript security remain open. This research control does not change ONNX, the production prover or Akita.

## Evaluation

### Acceptance Criteria

- [ ] Verify the integer, wraparound and accumulation bounds in Lean. Test a validated 215-polynomial schedule with independent signed endpoints and PCS verification.
- [ ] Test winner and tie rules, empty padding, the partial final vocabulary block, positive and negative clamp edges, both signs and top bits. Reject inflated scores, altered IDs, mutated input data and malformed proof messages.
- [ ] Verify all 24 slot reductions, conserved predictions, routes, both lookup products per layer and the trace and registered model openings. Verify isolated slots 0 and 23 without trusted head values.
- [ ] Account for bytes, exposed prover work, input production, head stages, peak memory and the remaining conditional semantics. Include the uniform geometry cost on earlier layers.

### Testing Strategy

Use the signed-plane CPU controls and an independent calculation of the weighted logit and input equations, then audit the bounded H100 replay. Finish with the repository checks.

### Performance

Compare with the binary-count experiment. Include the full replay through proof receipt, the extra planes on all blocks, setup and the side inputs.

## Design

### Architecture

Use `bench/akita-opening-chain/research/last-decision` to extend the count worker. Compute the head during the last layer, delay its projection until the ordinary local work ends, and evaluate its two linear forms and bit test in the last trace's feature and time rounds. Use the masked public factors and packing in [I0257](../research/intents/I0257-last-decision.md).

### Alternatives Considered

Using all public logits would add a large public vector. Opening a separate small group adds a different catalog and another proof. A specialized final schedule could avoid uniform padding.

## Documentation

Include a complete wire description, reproducible build and verification commands, the resulting measurement and limits.

## Execution

Validate the arithmetic and schedule. Run the full worker under the existing automatic stop and idle deletion policy. Independently verify the recovered evidence.

## References

- [Earlier first maximum](../research/intents/I0142-roomy.md)
- [Conditional local projections](../research/observations/O0100-live-trace.md)
- [Reference model](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#8-embedding-head-and-output)
