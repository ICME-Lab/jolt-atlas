# Akita model opening from normalized low words

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Maverick product opening](akita-maverick-products.md), [single root](akita-single-root.md) |
| Supersedes | — |

Status is `proposed` until the implementation merges, then `implemented`. A spec is frozen at
merge. It records what was decided and why at that point in time. The code is the source of
truth for current behavior, and nobody updates old specs when the code moves on.

## Summary

The real product opening relied on an unverified projection before rotation and rounding. Test whether a range check on the low word can instead provide its input while preserving a single model opening and the 52 input families. Measure the cost of challenges arriving after the first inference.

## Intent

### Goal

Verify the conditional statement from [I0246](../research/intents/I0246-shift-opening.md) on all 24 slots and the real registered integer Maverick, including a locally checked single-client packet.

### Invariants

- Use the same five-shard identity, earlier validated calibration and independently held registration pin as [O0090](../research/observations/O0090-restart.md). Verify both persisted arrays against an external receipt and recheck the registration. Do not use past proof bytes as inputs.
- Use the first 24 complete windows of the earlier replay with the same integer interpreter and checks on each pass. Keep the exact ordered expert routes. Combine both down components before forming low digits. Treat the unshifted output head separately and preserve the partial vocabulary and router piece.
- For every shifted projection use the 17-bit low split and the normalized denominator. Combine the two public-transpose polynomials as in [I0243](../research/intents/I0243-virtual-low.md), with the old three high row bits. Use the new low row and time draws for the second trace. Match every terminal to the start of the column proof, including the scalars on all 52 input families.
- Bind the protocol version, registration pin, ordered input digests, coefficients and per-slot messages before deriving each dependent challenge. Keep the registration identity separate from the online session. Include the final state in the external Akita statement. A client supplies independent expectations for its three starting fields and 52 final input values. It must reject an inconsistent message, slot or boundary. Do not require any other client's values.
- The study changes only isolated benchmark code, records and theory. The atlas-trace contract, ONNX operator protocols, production verifier, FlashProve and Akita sources remain unchanged.

### Non-Goals

The starting fields and the terminal trace reads remain trusted. Proving the lookup tree, its counts and all nonlinear operations, embedding, output selection, zero knowledge and full Fiat–Shamir security are separate studies. The goal is a valid measured conditional reduction. Performance improvement is not an acceptance criterion.

## Evaluation

### Acceptance Criteria

- [x] Check the lift, fraction normalization and shared endpoint identities. Check the CUDA source with an independent host control for rotations, both shift classes, signed values, routing and the partial head.
- [x] Both 48-layer passes reproduce the 24 predictions and 589,824 routing entries by digest. Cover 59,265,515,520 shifted sites, 7,247,757,312 Q/K sites and the final head. Check the 24 transitions after 17 rounds.
- [x] Verify the 20 column rounds, 1,248 direct input reads, model column and response samples and an actual Akita proof at the new point. Require the original registration. Verify an isolated client on an independent host.
- [x] Reconstruct every client packet, exercise both inclusion depths and reject changes to the slot, external terms, paths, rounds, shared values and proof. Reject noncanonical elements, truncation and trailing bytes.
- [x] Record volume, preparation, replay and proof timings, actual bytes and bounded memory counters separately. Preserve only the small outputs and required public material.

### Testing Strategy

Use Lean builds, proof-term dependencies and axiom inspection. Compare a native compilation of the new arithmetic against Python integer and extension arithmetic and compile the exact device PTX. Run host controls before the device experiment, then recheck the saved outputs using a separate Akita verifier. Run the repository workspace checks at handoff. No ONNX, zoo or production protocol change is involved.

### Performance

One H100 in the approved location, with the original volume, watchdog and cumulative budget. Count the second inference and any scans over weights in host memory. Compare [O0089](../research/observations/O0089-maverick-products.md) within its limits. Use the same interpreted model and kernel boundaries across both passes and report the timing scope. The ONNX example does not exercise this proof.

## Design

### Architecture

Keep the new worker under bench/akita-opening-chain/research/shift-opening. Package the existing verified product code with a second trace mode and new public transcript. In the first mode accumulate the low and packed terms and two raw planes. Use a quadratic sumcheck over channel and time. Release the first trace and replay at the new point. Leave the compressed loader, setup, response engine and Rust Akita verifier intact. The public terminal table is derived from the pinned policy. Check a single path and the original setup on the host.

### Alternatives Considered

Retaining all raw int64 values would exceed the host quota. Moving the time draw earlier would change what is fixed before it. Duplicating the routed gate and up weights would enlarge the dense input. A list of all other hashes is a larger control for a single client.

## Documentation

Describe the packet layout, public files, reproducible controls, measurements, assumptions and unresolved checks in the benchmark directory and research graph.

## Execution

Register the algebra and policy analysis first. Build the two-pass worker, message checker and local controls. Recheck the cost bound and mount before the H100 trial. Verify all retained outputs before drawing conclusions.

## References

- [FlashProve integer model](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md)
- [Normalized leaf](../research/observations/O0093-normalized-leaf.md)
- [Shift inventory](../research/observations/O0092-aligned-shift.md)
- [Inclusion paths](https://www.rfc-editor.org/rfc/rfc9162.html#section-2.1.3)
