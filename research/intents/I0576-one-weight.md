---
id: I0576
from: [I0001, I0053, I0432, I0523, I0543, I0559, I0575, F3858, O0248, O0258, O0261, O0276, E04051, E04053]
keywords: [Qwen3-0.6B, single weight, outlier, clipping, Q12, O projection, quality, ablation, signed correction, once24, GSM8K]
---

# How much does one exceptional attention output weight matter?

[O0276](../observations/O0276-deferred-updates.md) finds one O weight below −2048 among 58720256. At zero-based layer 5 and output 13, the coefficient at inner index 700 is −2432 in Q12. The model is the [one-refinement integer procedure](I0543-short-prefix.md). Before any change to its output arithmetic a single registered point correction can preserve the coefficient exactly. What would deliberately changing that integer cost?

## Predictions before measurement

Let y be component 700 of the unrounded mixture of V for a position. This is the 61st coordinate of zero-based query head 5, which reads KV head 2. The embedding and all inputs to this projection are unchanged at a supplied prefix. Replacing the weight by b changes exactly channel 13 of that residual by (b+2432)y. In real model units divide by 2³⁴. The next direction may change through its chosen divisor or any individual rounding. Later attention reads earlier keys and values at changed states. Counting modified weights gives no general bound on the final token.

Choose −2048 as the closest signed-12 alternative. Use −384 separately to omit the point correction and zero for ablation. Compare the same base with no other changes. A literal reduction modulo 4096 would yield +1664, a different operation. Keep the registered weights and existing experiments intact. Every changed magnitude here is smaller. The absolute O envelope is therefore still sufficient if the changed trajectory satisfies the original hypotheses.

## Evaluation

Start with the [same 64 fixed inputs](../observations/O0261-connected-claim.md), recomputing all layers, all prefill and every target through the supplied end. Compare the full softmax at unit temperature, the top choice, target loss and the same seeded sampling decisions against once24. Also compare against the original BF16 reference. Check the local integer difference on every live position. This test can see a change that a free-running answer score would miss.

Separately compare the whole [1063-question panel](../observations/O0258-short-prefix.md) with the same sampling tape, stop rule, denominator, address guard and exact grading. Count gains, losses, complete stream matches and paired uncertainty. Treat clipping as the primary contrast. The more distant substitutions probe sensitivity. The task set has been used in earlier exploration. A changed stream is neither inherently better nor inherently worse. Keep the costs of any exact correction and any inference change separate.

## Where a change first enters the normalized trajectory

At a fixed positive divisor d, a changed residual X′ = X + δ at one coordinate k changes the maximized [integer score](I0521-discrete-radius.md) by

    (Xₖ+δ)² − Xₖ² − ((Xₖ+δ)−d H′ₖ)² + (Xₖ−d Hₖ)².

If the rounded code at k stays h, this simplifies to 2d h δ. No other channel need be reevaluated at that divisor. Test both the passing divisor and its immediate predecessor, recomputing the single nearest code at each. An unchanged pair of signs preserves the chosen divisor. The rounded code can still move.

There is also a criterion for preserving the direction while allowing the divisor to move. For a prescribed integer vector H intersect all the intervals

    (2Hⱼ−1)d ≤ 2X′ⱼ < (2Hⱼ+1)d.

Take the first and last allowed ladder points l and u inside this intersection. An empty intersection excludes H. Otherwise H is still the direction exactly when the upper point passes and the ladder point just below l, if present, fails. The test uses the true maximized score at the predecessor. Reusing H there without justification could give a false negative.

For a supplied sequence retain the perturbation vector at all positions after the edited projection. For as long as the required normalized rows are identical, causal attention and FFN inputs are unchanged, so the original updates add to both residuals. This permits testing the first divergence on the old trajectory. A later reconvergence or task-level change needs its own test.

[F3860–F3867](../Akita/OneWeight.lean) and the [axiom audit](../../bench/akita-opening-chain/results/one-weight/axioms.log) establish the per-coordinate change, exact recentering, score and direction tests and propagation under equal direction arrays. They give no distributional guarantee after those arrays differ.

[All fixed requests](../observations/O0278-one-weight.md) showed many changed internal entries alongside a small net change in target matches. [Joint offsets](../observations/O0277-axis-offsets.md) preserve the entire O grid within 12 bits. The corresponding 11-bit obstruction in the affected block survives even the clipping operation.

[O0287](../observations/O0287-one-weight-tasks.md) completes the paired generations. Individual answers often change even at the smallest perturbation. Keep the original value in the registered author. Any case for clipping should include a measured cost saving after accounting for the existing exact correction.
