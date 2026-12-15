# One registered Maverick opening after layer-local comparisons

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Low products](akita-low-products.md), [Shift opening](akita-shift-opening.md) |
| Supersedes | — |

## Summary

Connect 48 independently drawn low-word terminals per request to one registered Akita model opening in the same real 24-request replay. Price the transition, public data and trusted inputs independently.

## Intent

### Goal

Determine whether local reductions can keep the model verification shared when equality weights at every layer and slot differ. Complete occurrence, row, role and column proofs in a single run. Preserve a stand-alone verifier for one request.

### Invariants

- Retain the fixed model, integer policy, predictions, selected experts, rotation and registration. Use Akita for every PCS. Preserve the previously checked low-word transcripts exactly.
- Compute a high-word correction on each layer and slot. Include scaled padding. Bind the normalized read, occurrence state and correction before seven row draws. Both down projections use the same coefficient. The unshifted output head has a separate claim.
- Bind all local results before fresh layer mixing. At the common point push layer weights into disjoint inputs. Keep the 16 and 5 shared role evaluations on the matching routed model pieces. Check all 24 column anchors, 1,248 direct input reads and the common 373 model values.
- Each client can verify without the records of other clients. Bind its own data at every shared draw. Reject malformed elements and changed local and shared proofs. Only the independently trusted data can fix the high corrections, head and final input projections.

### Non-Goals

The proof is conditional. It does not authenticate the trace, high words, route constraints, input projections, embedding, final decision or all public parameters. No zero knowledge or complete Fiat–Shamir analysis is claimed. No changes to the production operators.

## Evaluation

### Acceptance Criteria

- [ ] Verify the contraction and conditional error calculations, including zero sensitivities and arbitrary layer-specific role coefficients. Test packing, rotation and the summation order independently on the host.
- [ ] Confirm 24 tokens and the route digest, all 1,152 live low proofs and high corrections, 49 local claims per slot including the head, 14 shared row and role rounds and 20 column rounds in one replay. Confirm an exact match with the prior low proof archive.
- [ ] Verify every client's common statement, all direct inputs and the Akita proof. Exercise two isolated readers with complete public counts for their sampled layers and explicit boundaries elsewhere. Reject altered statements, claims, messages, paths, framing and Akita proofs.
- [ ] Report actual memory, reader and phase times, independent verification and communication. Identify remaining assumptions and compare with separate measurements without double counting.

### Testing Strategy

Use the original unmodified manifest as the source of the worker. Build PTX and host controls before rental. Run one bounded study worker at a time with the existing volume and automatic idle handling. Collect an immutable digest of all occurrence records and compare every record locally. Keep representative histograms. Use repository checks at handoff.

### Performance

Measure the same inputs as the previous occurrence test and partial row proof. Separate preprocessing, online work, verification and export. No performance threshold is assumed.

## Design

### Architecture

Use a layer-local buffer for original unshifted outputs and shared input vectors. Produce keys after releasing the matrices. Group occurrences into two 12-slot workspaces used sequentially. Reduce the rotary-dependent row axes while the original products still exist. Save the time-projected inputs and per-layer rows, then release the raw values. Fold rows and roles across all layers from the final transcript. Verify the registered model with the common point. Use the existing column engine and independent Akita verifier.

### Alternatives Considered

Replaying earlier terminals without regenerating the key products can understate the live memory requirement. A second inference would regenerate the time projections at extra cost. Independent model proofs per layer lose the shared opening. The terminal proof, layer count and data transport remain research choices.

## Documentation

Document packet framing, transcript order, index maps, memory assumptions, costs and independent replay instructions. Preserve the distinction between archived roots and checked public counts.

## Execution

Test the algebra first, then the real layer capture, common model proof and isolated clients.

## References

- [Layer-specific terminals](../research/intents/I0252-local-products.md)
- [Shared model reduction](../research/intents/I0248-reunite.md)
- [Single replay](../research/observations/O0095-row-sum.md)
- [Occurrence proof](../research/observations/O0097-low-products.md)
