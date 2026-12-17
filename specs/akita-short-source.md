# Test one signed digit at the complete vocabulary boundary

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-17 |
| Status | proposed |
| PR | |
| Depends on | [Split opening](akita-split-opening.md) |
| Supersedes | — |

## Summary

Measure exact short sources where the same projected vocabulary feeds both an integer decision and a real Akita opening. Keep each schedule's public information and verifier work visible.

## Intent

### Goal

Check whether reducing the number of digits can save time on the readout of fixed histories. Charge the changed schedule and every logical correction.

### Invariants

- Keep the registered logical weights, score computation, complete set of targets, prefix order, selector, policy, proposal, proof boundaries and checks of the previous experiment.
- Bind the catalog and its width, actual commitment, public correction list, model metadata and request in the transcript. Check reconstruction at registration. A verifier has no access to the raw matrix in this protocol.
- Reuse the retained row projections only with the correct low digit at the actual position and channel axes. Use a checked signed displacement and accumulation for every retry.
- Keep the host backend and all native verification. Split setup, commitment, storage, public metadata, proof bytes, device use, reader and policy replay from warm time. Preserve the same budget, mount, guard, local model and data exclusions.

### Non-goals

Changes to the inference procedure, prior trace proof, policy, private corrections and end-to-end speed claims are outside this comparison.

## Evaluation

### Acceptance criteria

- [ ] Prove the arithmetic facts in Lean. Check the real signed planes and both corrected calls against the native arrays. Reject an incorrect registration and an altered list at the reader.
- [ ] Compare both exact narrow registrations and the original one in rotated short and long CUDA trials on one device. Keep the same public input on each. Verify every packet and recover every original decision. Check a transferred packet independently.
- [ ] Record failure, variation, extra public bytes and apparent speed or memory changes. Retain separate timing of registration and the warm request.

### Testing strategy

Use the original reader and reference packets for the control, including the original CUDA code. Exercise the two new schedules in the CPU author with native array checks, the device author with native array checks and separate readers. Compare deterministic receipts within each schedule. Keep invalid registration and packet checks outside the timed pairs.

### Performance

At least three rotations of each layout for both direct and dyadic methods on 112 and 512 targets. Compare total warm time, native opening, callbacks, setup, transfer, verification and communication. Avoid inferring the time of a full inference proof from this boundary.

## Design

### Architecture

Use b=8 for a centered signed byte plus sorted point corrections, b=10 for one complete digit and b=12 for the reference with two digits. Keep the same natural row layout and CPU recommitment. Open S after subtracting the list's contribution from the logical claim. Contract the two channel bits outside the shorter ring into the corrected retained halves. Compute the Fold from the same resident W with one signed window per ring. Keep all other proof work intact.

### Alternatives considered

Per-row offsets are exact but cannot bring all vocabulary tiles into one byte. Widening the uniform contract reduces public data and may also change the shape of the native operation. Test the three alternatives within the same public application.

## Documentation

Record the local reconstruction, tested profiles, matched timings and limits with reproducible commands.

## Execution

Audit the identities, preflight the unaccelerated and accelerated code locally, build the worker locally, run the guarded comparison and validate public receipts after collection.

## References

[Width catalog](../research/intents/I0578-width-catalog.md), [single digit](../research/intents/I0579-short-source.md), [two-axis bounds](../research/observations/O0277-axis-offsets.md), [reference](../research/observations/O0269-split-opening.md).
