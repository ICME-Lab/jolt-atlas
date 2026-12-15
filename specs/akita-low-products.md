# Maverick low-word product proofs

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Shift opening](akita-shift-opening.md), [Maverick product opening](akita-maverick-products.md) |
| Supersedes | — |

## Summary

The conditional opening from a normalized terminal leaves membership of 59,265,515,520 low digits unresolved. Measure a complete occurrence product descent for the same 24 Maverick requests. Use the actual 48 layers, two public comparison points per histogram and the same normalization used in the model reduction.

## Intent

### Goal

Build and independently verify a per-slot proof of the two multiset product equations down to one trusted normalized evaluation. Price the count table explicitly and separate this work from model authentication.

### Invariants

- Use the original five GGUF shards, pinned integer conversion metadata, 24 requests of length 1,024, ordered predictions and routing digest of [O0095](../research/observations/O0095-row-sum.md). Use the same 408 site parameters. Do not change any FlashProve source, the atlas-trace behavioral contract, ONNX protocols, production tests or Akita.
- For Q/K use the exact signed rotary output or the prescribed factor of 4,096. Take a combined down projection only after all routed additions. Respect expert position order. Exclude the output head. Check all physical layouts against the logical site inventory. Use an identity leaf on every padded row. Count only live values. Avoid truncating 17-bit words and use sufficiently wide address arithmetic.
- Bind the public context, layout, layer, slot and count data before the two pole draws. Check the count mass and both count products. Derive every subsequent challenge from the current state and ordered messages. Keep the copy coordinate in the upper levels. Correct using the Boolean intersection of the active masks before descending the final level with an interpolated pole. Preserve the physical row and time order.
- Apply the complementary-lift change of variables only after the 20 dense bits. Keep the public mask contribution at the normalized endpoint. Check the final ordered linear read against the trusted result of a direct contraction. Support zero, one and zero-total endpoint weights. Reject malformed fields, wrong slot or public data, altered evaluations and invalid framing.
- A client only needs its own public counts, context, proof and trusted endpoint. Keep an independent host replay for representative slots of both layer types. Recheck every transcript against its recorded roots, count digest and endpoint with the same verifier. Use Akita for all polynomial commitments. This experiment introduces no new one.

### Non-Goals

The histogram is public. This test does not authenticate the source of the trusted endpoint, private counts, high digits, nonlinear trace or final decision. A replay of a recorded root without the histogram cannot verify the count equation. Keep this distinction explicit. No privacy or complete Fiat–Shamir bound is claimed.

## Evaluation

### Acceptance Criteria

- [ ] Pass the schedule, weighted-round, pole and padding controls of [O0096](../research/observations/O0096-late-scale.md) and a synthetic descent including message changes and independent public checks.
- [ ] Verify all 24 predictions and 589,824 selected expert indices by digest on a single H100. Count all live and padded keys. Produce both roots and one final normalized read for each of 1,152 layer-slot pairs.
- [ ] Check every count product and every direct endpoint on the worker. Replay all 1,152 transcripts on an independent CPU against their recorded boundaries. Check at least two instances from public counts on that host. Reject changed inputs and proof components.
- [ ] Report elapsed work, reader behavior, peak counters, wire sizes, additional public storage and the assumptions needed to continue into the common model proof.

### Testing Strategy

Build the SM90 PTX on the host. Test the polynomial identities, transcript and masks without any paid worker. Perform a single bounded GPU experiment with real inputs and a separate CPU-side reader. Use the standard repository checks at handoff. No production operator or example exercises this standalone benchmark.

### Performance

Keep the existing volume, expense guard and automatic lifecycle. Distinguish preparation, inference, count construction, source proof, table verification and direct endpoint verification. Report host synchronization and proof serialization within their actual measured intervals. The goal is a measurement. No speed threshold follows from earlier runs.

## Design

### Architecture

Keep the scripts and CUDA source in bench/akita-opening-chain/research/low-products. Use the previous isolated model worker, with the product proof replacing its model-opening stage. Capture one layer of 32-bit keys for the 24 slots. Generate the upper tree for both poles, reclaim each dead parent region for the next child folds and expand the bottom level on demand. Use per-slot local challenges and an external verifier with no peer transcript. Store artifact manifests, transcripts, timing counters and selected histograms. Preserve the checks for each complete layer if a later layer fails.

### Alternatives Considered

A fraction tree carries both coordinates through the upper levels. A scalar tree with explicit counts permits a simple public verification control. The two-probe proof costs more internal products than a single probe. Their shared bottom level and the conditional comparison bound motivate measuring this variant first. Keeping both expanded leaf copies in addition to the two upper trees exceeds available device memory.

## Documentation

Document the packet, conditional input, active positions, comparison order, control coverage, timing boundaries and reproduction. Add observations where the measurements affect [I0001](../research/intents/I0001-goal.md).

## Execution

Check the weighted change of variables and pairing, then the synthetic host transcript. Run the device worker with independent idle handling. Validate the archived material before drawing conclusions.

## References

- [I0251](../research/intents/I0251-low-products.md)
- [Paired challenges](../research/intents/I0216-two-points.md)
- [FlashProve product levels](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md)
- [Layer-local continuation](../research/intents/I0248-reunite.md)
