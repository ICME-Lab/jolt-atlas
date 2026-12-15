# Binary low-word counts in the Maverick trace opening

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Live trace](akita-live-trace.md) |
| Supersedes | — |

## Summary

The 48 low-word histograms cost 25,165,824 bytes per request. Check the two occurrence products against committed counts, retaining a single trace opening per layer.

## Intent

### Goal

Demonstrate whether count verification for [I0256](../research/intents/I0256-binary-trace.md) can fit the current 24-request, 48-layer replay with no histogram input for an isolated recipient.

### Invariants

- Preserve the model pin, integer inputs, layout of the existing projections, shifts, active masks, routing ties, token outputs, two separate comparison challenges and independent model check.
- Fix all count digits in the corresponding trace commitment before the two comparison points. Use public model, slot, catalog, request order, layer and commitment to derive them. Never assume a count digest or a product root is correct.
- Check both weighted products. Bind 64 roots before joining them, keep the two-copy axis in all 17 levels and recover the exact multilinear leaf coefficient at the trace point. Absorb the table history before drawing the new coefficients. Check digit validity and total active mass.
- Check each client packet without its peers. Verify the model and trace PCS proofs with independent CPU executables. Reject noncanonical field and framing data.

### Non-Goals

Leave production proving, ONNX inference, Akita APIs, public model registration and source caching unchanged. This experiment confers no count privacy. The remaining trace semantics, state links, output and full transcript security require separate arguments.

## Evaluation

### Acceptance Criteria

- [ ] Check the Boolean leaf, integer mass, copy axis, public coefficient and response bounds in Lean. Check the full plan, signed limbs, a sparse Akita proof and independent table controls.
- [ ] Validate all 1,152 active counts, two comparison products each, 48 complete trace statements, 1,248 late inputs and the registered model statement on one real replay. Compare all routes, outputs and histogram digests.
- [ ] Verify every slot's reduction from its own data and run two recipients in isolation with no counts, trusted roots or count digests. Challenge the root order, a compensating root change, bit and mass equations, table transcript, framing, trace paths, openings and model proof.
- [ ] Measure online, setup, product, trace and verification work, memory, public and trusted inputs and recipient bytes. State precisely which parts of integer inference remain conditional.

### Testing Strategy

Use algebra and negative cases on the host. Rebuild the 200-polynomial catalog and check its partial and response mapping. Use a bounded replay on the approved H100 and network volume. Audit fetched evidence independently and run repository checks at handoff.

### Performance

Compare total online latency, peak allocation and communication to the same scheduling choice in the live trace. Count precommit histogram construction and all table work.

## Design

### Architecture

Add a research worker under `bench/akita-opening-chain/research/binary-trace`. Extend the signed planes and trace equations, use the two-modulus callbacks at the new dimensions and keep the model worker. Join the roots in bit, pole order and append one address coordinate per level. Require the projected table coefficient to use product-weighted moments. Record the archive, wire encoding and remaining trusted head values.

### Alternatives Considered

A public compressed histogram would depend on the count distribution and still supply the full witness to the client. A separate PCS would add another independent proof. Removing the pole axis at the last gate would require the private product of two digits.

## Documentation

Include explicit byte counts, construction and verification commands and a research observation.

## Execution

Prove and validate the new formulas first, prepare and test the whole worker, then measure and verify the replay. Keep the independent stop and idle expiry guard.

## References

- [Binary counts](../research/intents/I0167-multiplicities.md)
- [Occurrence products](../research/intents/I0251-low-products.md)
- [Packed trace](../research/intents/I0254-packed-trace.md)
