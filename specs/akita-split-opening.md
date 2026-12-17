# Retain the row split for the native Akita opening

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-17 |
| Status | proposed |
| PR | |
| Depends on | [CUDA readout](akita-cuda-readout.md) |
| Supersedes | — |

## Summary

Consume the two still distinct halves of the signed vocabulary projection as the source of the native opening partials. Execute the later sparse response with signed integer additions on the same device.

## Intent

### Goal

Price the two large source operations within a complete readout on a single H100. Use the exact same registered matrix, query, challenges, proof and reader as the reference.

### Invariants

- Keep the registered column order, point, both final row branches, projection of every polynomial, all policy bytes, all inactive leaves and original grouping.
- Preserve the upstream root schedule and all recursive work. Verify each source index, native shape, point and support before using a shortcut. Return every true digit in the required order.
- Check the worst intermediate sum before using a packed integer. Include repeated coefficients and negacyclic signs. Each response must depend on the actual fresh challenge.
- Account for staging, traffic, memory, device setup, cold registration, warm proof, verification, failures and instrumentation. Use the same storage, budget and independent guard as the preceding test. Keep the original checkpoint and proofs off Git.

### Non-goals

No change to the proof system or claimed security. No acceleration claim for the recursive proof, private policy, input to H or checkpoint conversion.

## Evaluation

### Acceptance criteria

- [x] Check the field identities, support bounds and packed carry, including signed endpoints. Compare both operations directly with the upstream CPU arrays on actual native inputs.
- [x] Compare original, shared partials and shared partials with CUDA Fold using one worker. Verify every complete packet and check the external deterministic digest. Keep separate measurements for native operations and all other costs.
- [x] Check the model identity and mounted cache, actual device and fees. Stop on collection and retain the idle guard. Report any discrepancy or apparent gain that does not survive matched workloads.

### Testing strategy

Use Lean, a native local control, an explicit arithmetic test for signed window indexing and at least one in-process comparison with the unchanged CPU operation. Retain independent reader checks, rotated workloads and the same negative tests from [O0266](../research/observations/O0266-vocabulary-proof.md).

### Performance

A previously visited matrix can still be charged twice at readout. Compare one extra half projection and a contraction on its channel axis to recomputing packing. Time and count every sparse call. Preserve comparisons on both long and short inputs and on both direct and grouped proofs. Keep the nominal kernel interval separate from the whole application.

## Design

### Architecture

Use the custom source interfaces of the pinned Akita backend. Keep ordinary registration on the CPU. Within one producer hold both position projections and their row point for the coefficient-packing request. In Fold, load the resident signed weights and pack the two balanced digits into one shared signed window. Unpack before reducing the partial results across blocks. Return the ordinary CPU Fold witness and leave the transcript and acceptance logic in Akita.

### Alternatives considered

A new layout could contract the row block earlier but would change the model commitment. Under the current layout a scalar cannot recover both blocks. The low plane of a byte compressor is different from the low radix-128 digit. Test the native operation first.

## Documentation

Provide commands, arithmetic conditions, local and remote records and limits on interpretation with the exploration graph.

## Execution

Build the candidate locally, run the arithmetic and CPU controls, then collect the matched CUDA observations and evaluate the remaining costs.

## References

[Split opening](../research/intents/I0567-split-opening.md), [shared rows](../research/intents/I0099-row-first.md), [alignment](../research/intents/I0103-aligned.md), [short accumulator](../research/intents/I0114-packed-response.md), [original proof](akita-vocabulary-proof.md).
