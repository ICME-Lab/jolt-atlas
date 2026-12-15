# Local column queries before releasing the layer

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Connected opening](akita-reunite.md) |
| Supersedes | — |

## Summary

The single registered model opening leaves late input reads after all traces have been released. Determine whether the original inputs can instead be queried within their own layer, with one model proof after the final layer.

## Intent

### Goal

Run one replay with two projections of each resident matrix. Keep a small scalar for each time-projected input and a short array of weight reads. Rebuild all late inputs from these values. Check the result with the same Akita verifier and model registration.

### Invariants

- Keep the integer source, requests, shifts, routing, selected experts, head and exact low-product transcripts. Check each denominator against the raw keys, including both down terms. Preserve the common physical model layout and the Akita PCS.
- Bind each slot's seven-round output and history before the layer's row and role point. Query every distinct projected input at the layer column point while its source still exists. Bind all those scalars and the terminal claims before a fresh common mixture. Use at most 20 local column bits.
- Keep ordinary and rotary inputs separate where necessary. Distinguish the two down inputs. Preserve the original slab addresses even where pieces cross a 1,024-slab boundary. Make the expert coordinate separable at the local query.
- A client must recover all 52 late input reads from its own local evaluations and public data. The trusted inputs must contain no late projection. Check them against independent GPU contractions. Verify both asymmetric path lengths and reject changed coefficients, reads, proof data, indices and framing.

### Non-Goals

This benchmark supplies early evaluations as a trust boundary. It does not provide the local trace commitment, nonlinear constraints, complete inference authentication or a Fiat–Shamir security claim. Leave production operators unchanged.

## Evaluation

### Acceptance Criteria

- [x] Check the early-column identities, overlap formula, address permutation and conditional error bound. Exercise routed and singleton columns, crossing slabs and padding independently.
- [x] Match the previous 1,152 occurrence proofs, all tokens, route digest and original registration. Complete 49 local groups and one global model proof. Measure the two resident matrix projections and the live memory.
- [x] Confirm that all 24 sets of 52 reconstructed reads equal independent direct reads. Parse all client packets, run individual Akita verification on both path layouts and exercise negative controls.
- [x] Compare costs, wire sizes, late dependencies and remaining authentication with the connected baseline.

### Testing Strategy

Build and check the host arithmetic, public catalog and SM90 kernels before a bounded live experiment. Use a separate CPU verifier. Retain the ordinal inputs and the two real histogram samples. Use repository checks at handoff.

### Performance

Price the extra column reduction, transpose and materialization as well as the final common statement. Report measured time, device allocation, host counters and communication before drawing conclusions.

## Design

### Architecture

Delay the large projected-input allocation until the layer matrices are gone. Split each live occurrence descent into three groups of eight requests. Form a common layer row, role and relative column point. Use the transposed projection to retain the weighted 22 rows, then discard the resident matrix. Rebuild the 52 physical vectors from the early evaluations for one ordinary common reduction and opening.

### Alternatives Considered

Replaying the entire inference after the model proof would recover the late inputs at a second inference cost. Committing all projected extension values would introduce a different encoding, additional openings and extra storage. Retaining the unprojected inputs would exceed the available memory.

## Documentation

Keep verifier instructions and measured evidence with the benchmark, including the inputs still assumed authentic.

## Execution

Check the theory and mapping before implementing the measured experiment. Use the same idle guard and retained volume as the comparison.

## References

- [I0253](../research/intents/I0253-early-inputs.md)
- [Connected reference](../research/observations/O0098-reunite.md)
- [Trace reductions](../research/intents/I0239-trace-inputs.md)
