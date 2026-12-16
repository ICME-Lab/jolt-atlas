# Spec for the Akita attention mask experiment

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-16 |
| Status | proposed |
| PR | |
| Depends on | — |
| Supersedes | — |

Status is `proposed` until the implementation merges, then `implemented`. A spec is frozen at
merge: it records what was decided and why at that point in time. The code is the source of
truth for current behavior, and nobody updates old specs when the code moves on.

## Summary

A shorter attention history can reduce the number of weighted reads and also change the output distribution and the length of generation. Compare two direct-from-BF16 integer Qwen3-0.6B trajectories on a common task panel and replay the complete attention subclaim on one common 1024-token input. Show exactly what is verified, timed and disclosed. This is a local research protocol.

## Intent

### Goal

Test whether a fixed mixture of full and local attention reduces warm proof time for the public [attention boundary](../research/intents/I0434-sink-proof.md) and where it falls on a paired task-quality screen.

### Invariants

- Pin the g26 gains, table, positions and all arithmetic other than visibility to [O0154](../research/observations/O0154-grid-transfer.md). The fixture exporter checks model and corpus hashes and full-control predictions. Select whole physical heads on the validation split alone. Reuse a mask at every length. Review the split and scoring rule against [E03018](../research/events.md).
- Preserve the [atlas-trace contract](../crates/atlas-trace/src/lib.rs) in full. Neither path calls that engine. Its scale, Euclidean remainders, lookup semantics, overflow policy and padding are untouched. The experimental mass grid, direct gaps and occupied slots have their own checks.
- Authenticate Q,K,V,Y and mask before sampling. Bind every winning position, mass and rounding residual, check their ranges, recompute the winner score and use the same integer exponential table. A false output or an ineligible maximum must fail except for the conditional reduction errors in I0434. The reader computes terminal claims from the public arrays without the producer's dense score list. Check the prefix contraction against literal reads and each final output against the exported trajectory. Test tampering.
- Use the same signed polynomial and native Lagrange opening on both paths. Bind the histogram before both poles, all fraction roots before the table batching coefficients and the reductions before the opening. Require canonical field encodings, transcript exhaustion, nonzero denominators and a fixed schedule. Hold ordering by code review and use negative controls on the commitment, public data, advice, reductions and opening.
- Count all supplied data, including the large disclosed rounding witness. Use the same timer boundaries in both paths and identify failed or aborted trials. Review the recorded files and reproduce aggregate arithmetic.

### Non-goals

Whole-model verification, training, proof of the sampler, hidden intermediate values, production security certification, new ONNX operations, a common numerical accuracy tolerance across tasks, performance guarantees on other machines and model downloads are outside this comparison.

## Evaluation

### Acceptance criteria

- [ ] Replay the O0154 control digests, freeze all physical masks, report window quality and matched generation results including the primary 128-group mask, uncertainty, failures, caps and per-correct workloads.
- [ ] Export all 28 layers at offset 100000 with the same 1024 input IDs. Verify every rounded output on both trajectories. Check 235110400 vs 132235264 active pairs, the true physical block sizes and one opened late polynomial per proof.
- [ ] Check the native opening in an independent process with access to the public stage, trusted catalog and packet. Check literal endpoints against the interval reduction, reject changed inputs, bad ranges, wrong roots, commitment and opening bytes, and malformed framing.
- [ ] Record at least three matched runs in alternating order when both traces fit. Report producer and verifier medians, component costs, peak memory and separate byte counts. If data do not fit the fixed alphabet, record the failure and make no speed comparison under a changed statement.
- [ ] Separate measured stage times, eligibility and whole-proof projections, including unresolved or negative outcomes.

### Testing strategy

Use the offline MLX exporter, paired score and count checks, standalone dev-profile Rust tests and public reader mutation checks. Run the root workspace format, warnings-denied Clippy and nextest checks as in the Rust workflow. The experiment is outside production Cargo targets. It changes no import, trace, op surface, proof site, zk feature or zoo contract. No new production probe model is required.

### Performance

Use the standalone release driver on Qwen3-0.6B, four Rayon threads and the same paired session. Expect fewer occurrence steps at 192 full and 256 local heads and similar commitment, opening and projection work. A slower result is informative. Report the observed effect and variability without a pass threshold. Include peak resident memory and keep the working set bounded by processing one block at a time. The ONNX `prove` benchmark does not execute this protocol.

## Design

### Architecture

Under [bench/akita-opening-chain/research](../bench/akita-opening-chain/research), `sink-quality` supplies the mask, data and task contrasts. `sink-proof` uses the existing Qwen field codec, weighted fraction rounds and native Akita setup in the standalone workspace. Encode the late histogram in one 20-variable Signed<16> polynomial. Fold the paired top trees, correct both parent endpoints and share the final descent. Use explicit block roots and prefix contractions. Keep intermediate arrays and proof packets in scratch. Save only digests, reproducible sources and compact results in the repository.

### Alternatives considered

Slot counts alone miss fixed costs. A per-score commitment obscures the benefit of direct gaps. A full inference integration would couple the experiment to the choice of quantized model and the implementation of every other operator. Public residuals isolate this question and incur substantial disclosed bytes. A separate diagonal tail is a valid full-context control.

## Documentation

Keep the assumptions and derivations in research nodes and the exact invocation, evidence and limits alongside each experiment. The production README and public crate documentation have no behavior change.

## Execution

Freeze the controls and layout, then export and check trajectories. In parallel with local inference prepare the standalone proof driver and tests. Run the timed comparisons without other model jobs. Record all supported and unresolved statements at their tested scope.

## References

[Objective](../research/intents/I0001-goal.md), [quality criterion](../research/intents/I0432-quality-time.md), [packed masks](../research/intents/I0433-sink-slots.md), [two-point descent](../research/intents/I0216-two-points.md), [weighted lookups](../research/intents/I0286-affine-lookup.md), [DuoAttention](https://arxiv.org/abs/2410.10819), [pinned Akita](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99).
