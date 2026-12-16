# Spec for a common-mass attention projection

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-16 |
| Status | proposed |
| PR | |
| Depends on | [Attention mask experiment](akita-attention-mask.md) |
| Supersedes | — |

Status is `proposed` until the implementation merges, then `implemented`. A spec is frozen at
merge: it records what was decided and why at that point in time. The code is the source of
truth for current behavior, and nobody updates old specs when the code moves on.

## Summary

The common Q20 probability scale in [I0435](../research/intents/I0435-common-mass.md) allows a single rounding after the output matrix. Compare the public advice needed to check this computation with a bound 16-bit upper word and shift, a virtual low word and two virtual threshold slacks. Both procedures must verify the same integer output at each mask. Measure the cost of removing the large disclosed rounding array.

## Intent

### Goal

Prove and independently replay the [I0436](../research/intents/I0436-virtual-mass.md) projected-output relation on a shared 1024-token input for all 28 layers using native Akita, with a disclosed control and a compact treatment.

### Invariants

- Check the mask, fixed g26 units, table and signed implementation against the exported input. The normalized row has exactly 2²⁰ weight units. Use the first passing shift, nearest rounding with positive half offset at 32 bits, no rounding between V and the Q12 output projection. Enforce integer bounds for Q,K,V,W, the accumulated product and the supplied output. Check the observed envelope, the public table hash and all integer results on replay.
- Preserve every clause of the [production contract](../crates/atlas-trace/src/lib.rs) by isolation. This model-specific normalization, remainder representation, padding and output rounding apply only inside the offline experiment.
- In compact mode bind early signed words and exact range counts before the paired product tests. Every high word and both slacks must enter the range checks. A malicious producer must be unable to change any output, force a second passing threshold, drop a live key, omit a high limb or silently select a different mask except for the stated conditional errors. Check formulae in Lean and test false data, root, terminal and PCS claims.
- Hold address and challenge order by review. Predecessor membership depends on the preceding fresh slack point. In both modes fix the two cross totals before mixing, the frequency commitment before sampling two poles, and all dependent terminals before their final random combination. Reject noncanonical packets and zero denominators. Pin the relevant catalog. Test the native opening with a separate reader.
- The public stage contains rotated Q,K,V, registered W, projected o and the mask and table. The compact reader has no access to the producer's unrounded sums, array of gaps, shift assignment or output remainder array. The control explicitly charges those disclosed words it uses. Check size, scope and timing boundaries in raw results.

### Non-goals

No claim about private activations, complete model binding, generation proof, full-request timing, worst-case model quality or production cryptographic security. The operator is an isolated research boundary. No external compute service is needed.

## Evaluation

### Acceptance criteria

- [ ] Account for the precision and mask screen, the 32-bit and 40-bit lifts and actual observed envelopes. Match independent integer projections at selected rows.
- [ ] Authenticate a single 25-variable upper and shift polynomial and a 20-variable packed table with one grouped opening. Test range and fraction terminal consistency, two shifted comparisons, limb recovery and the linear sumcheck.
- [ ] Independently verify packets against the same public stage in both modes at both masks. Include corrupted public data, counts or advice, commitment, range, gap, linear and opening messages. Record diagnostics.
- [ ] At the 1024-token fixture report at least three matched repetitions, four Rayon threads, ordered rotations, medians, phase timing, peak resident memory and total transmitted bytes for both public and compact modes. Do not infer a change in complete proving time.
- [ ] Record if either predetermined trace exceeds the table or signed capacity. Keep controls equivalent when extending an honest table. Separate eventual empirical quality evidence from arithmetic and timing.

### Testing strategy

Use standalone dev tests for the arithmetic reductions, MLX fixtures with CPU reconstruction and paired direct-from-BF16 trajectory analysis, release benchmark runs followed by separate verification and negative checks. Reuse the root Rust format, warnings-denied Clippy and nextest workflow at handoff. No change to the ONNX importer, op surface, production transcript, zoo, zk feature or real-model CI gates.

### Performance

Expect compact mode to reduce disclosed bytes and increase range and opening work. Expect shorter masks to reduce the occurrence phase. Report negative or inconclusive results. Count setup and reading separately from a warm in-memory proof. Use the standalone release program on the same public input, since the ONNX example cannot execute this model rule. Keep the largest live reduction bounded by one layer, one occurrence block or the projected short source.

## Design

### Architecture

The [experiments directory](../bench/akita-opening-chain/research) contains `common-quality` for integer inference, `common-layout` for validating catalog profiles and `common-proof` for the offline Rust comparison. Reuse the weighted tree from `sink-proof`, the signed field codecs from `qwen-fold` and standard native Akita setup. The pair catalog from `common-layout` supplies the 25-variable early profile and its grouped opening. Use a one-polynomial profile to open just the late table on the disclosed path. Keep the compact and disclosed domain tags distinct.

### Alternatives considered

A second rounding before the output matrix changes the function and needs more coordinates. Proving every early word with a dense table of extension weights is avoidable by the [channel cut](../research/Akita/ChannelCut.lean). Keeping the two mass slacks as early inputs is also feasible. The virtual equations exploit the two adjacent columns already read by this operator. A public histogram trades 262144 bytes for an elementary multiset comparison.

## Documentation

Document commands, acquisition and checks in the experiment folders. Use research nodes for the proof conditions, measured outcomes and limits. There is no change to production usage.

## Execution

Validate both layouts and fixtures. Implement the paired product, its reduction to the two exponent directions and a common low-axis sumcheck on both polynomials. Combine all shift reads after binding the gap terminals. Run alternating controls under one timing policy and save compact data and the replay recipe. Keep model arrays in scratch.

## References

[Performance at an acceptable quality level](../research/intents/I0432-quality-time.md), [paired reductions](../research/intents/I0216-two-points.md), [earlier paired slack test](../research/intents/I0180-slack-weights.md), [two-function fold](../research/intents/I0426-unit-columns.md), [Akita](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99).
