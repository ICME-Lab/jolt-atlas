# Delayed residual links and the two endpoint checks

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Router ranges](akita-router-ranges.md) |
| Supersedes | — |

## Summary

Connect 48 incoming states with 47 delayed boundaries. Use a registered Akita embedding proof for the first state and an exact calculation on a disclosed last row for the final decision.

## Intent

### Goal

For each fixed 1,024-token input require the committed states to connect the intended embedding to the final normalized head input through the same rounded increments as the model proofs. Evaluate resources on the 24-request replay.

### Invariants

- Choose every internal projection after both adjacent registrations, in order. Use the very same claimed value on each side and independent mixtures before the trace rounds. Retain retry inputs until the response is complete.
- Use the same 237-polynomial Akita catalog for embedding and layer proofs. Bind the 32-bit embedding table to a separate externally supplied pin. Bind the request and positions before the projection. Preserve repeated token mass and zero padding.
- Bind the entire public last row before its projection and the head weights. Check exact integer normalization with the pinned parameters, the implementation domain and the projected input used in the decision. Retain both count checks and router constraints.
- A client reads only its tokens, response, verifier material and slot messages. Count declared rows and scores, proof sizes, verification inputs, physical sources and memory peaks.

### Non-Goals

This does not establish all internal integer ranges or that normalization, attention and gating use the correct operands within each layer. The GGUF transformation, complete soundness, privacy and production code changes are separate.

## Evaluation

### Acceptance Criteria

- [x] Check the integer and projection identities in Lean, including the delay requirement. Verify a queued two-registration sparse control on the actual catalog with independent verification.
- [ ] Check the public last-row norm and embedding layout independently. Test changed claims and registrations, repeated token indices, endpoint padding, signed values, a last-row change that preserves the head input and a changed request.
- [ ] Reproduce all 24 tokens, projected values and routes with two endpoint proofs, 47 internal links, 48 trace openings and a single large matrix proof. Verify individual slots without peer requests or model arrays.
- [ ] Report the costs of both registrations, fresh worker load, online and exposed work, packet bytes and peak resources. State the remaining conditions for a complete inference proof.

### Testing Strategy

Use host controls, the pinned H100 workload with independent checks and the repository checks. Keep the original verification evidence on disk.

### Performance

Distinguish setup and online costs and report both. Charge retained sources through their last use. Compare the changed memory and latency with the conditional router run.

## Design

### Architecture

Use `bench/akita-opening-chain/research/state-link`. Snapshot the incoming state before attention mutates it. Use 15 additional planes per slot and a queue of up to two unopened registrations. Check [adjacent states](../research/intents/I0259-state-link.md) in their local sums. The [embedding reduction](../research/intents/I0260-embedding-group.md) uses 18 vocabulary rounds. Carry one last row and compute its norm with the pinned integer rule.

### Alternatives Considered

An early point admits an adaptive next state. Retaining every state and opening all at once requires additional copies of past traces. Public embeddings would substantially increase client traffic.

## Documentation

Give reproducible commands, encoding, transcript order, costs and a clear boundary of the checked statement.

## Execution

Validate the catalog and mathematical conditions before testing the queued host. Verify the endpoint and state controls, integrate the worker and audit each captured opening.

## References

- [Earlier embedding link](../research/intents/I0155-embedding-link.md)
- [One pending response](../research/observations/O0102-overlap-trace.md)
- [Final decision](../research/observations/O0104-last-decision.md)
- [Integer inference](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md)
