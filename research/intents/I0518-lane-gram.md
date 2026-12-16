---
id: I0518
from: [I0001, I0102, I0117, I0159, I0160, I0162, I0192, I0471, I0507, I0513, I0516, I0517, F0784, F0785, F0792, F0794, F0809, F0810, F0812, F0813, F0816, F3231, F3424, F3474, F3478, O0024, O0026, O0230, O0232, E03646, E03649, E03651, E03652]
keywords: [short integer, time Gram, energy, late join, channel contraction, occupancy, rank switch, identical transcript]
---

# Can short integer products survive up to the projected lane point?

The [dense implementation](../observations/O0232-centered-normalization.md) spends about 1.7 seconds in the same time and channel reduction for any of its three arms at 1024 positions. It stores X,Y,A and their three coefficients as extension values even where some are zero. At 57 × 1024² this is 5737807872 bytes. The [existing Gram method](I0162-energy-window.md) applied to channel rounds with a constant weight. Time-first normalization has an independent random energy weight on every time row and a dense binary projection on the last few axes.

## Use the short Gram before the late join

For each block of four physical times within one stage take Gᵤᵥ=ΣⱼXᵤⱼXᵥⱼ. Compute its upper triangle in signed integers. The honest domain of the explicit fallback makes every partial sum smaller than 2⁵⁶. The reader continues using the same independently checked bounds on recomposed field elements.

For any partial time challenge use [F0810](../Akita/EnergyWindow.lean) on the two axes together. At a pair with diagonal terms a,c and mixed b the polynomial before the row weight is a+2r(b−a)+r²(a−2b+c). The row weight folds separately as λ+rδ. Their product gives the same cubic as summing all channel expressions. In particular, using the Gram of time vectors that have already been multiplied by their energy weights would count the weight twice.

For any linear term with coefficient Σₖ Aₖⱼ Bₖₜ, form the public-channel contraction Σⱼ Aₖⱼ Xₜⱼ once for each active k. Fold it and B separately, then multiply. This is [F0792](../Akita/ChannelCut.lean) with roles reversed. The membership terminal has one column for each nonadjacent gain digit, one for the exceptional scalar times a full gain and three bare equality columns at most. Use a single weighted short X per channel, adding or subtracting it once for each signed digit. The direct high correction retains its own two short rows.

After two time rounds, restore only X using the first four equality weights. Carry its squares at the actual time weights for subsequent rounds. After log₂(m) rounds restore each necessary Y and A directly from the signed source. Rebuild all remaining coefficients from their small folded vectors. The first dense random weight arrives at exactly this boundary. The [late join](I0507-channel-join.md), channel check and high scatter can remain unchanged.

## Comparison

Keep the original reader, statement, commitment and all round messages, including the opening claims. A change in a single reduction byte at fixed inputs or moving an expensive operation to a new public proof would defeat this specific question. Include extra passes for the channel projections, raw Gram entries, restoring source values, high columns and writer. Compare peak residency and end-to-end warm proof times for all three arms, since the same improvement may also help the direct control.

The [partial-time identities](../Akita/LaneGram.lean) F3481–F3484 retain the independent time weight, the signed accumulator and the late projection. See the [axiom check](../../bench/akita-opening-chain/results/lane-gram/axioms.log).

All [48 paired packets](../observations/O0233-lane-gram.md) match under the original reader. The reduction of the time and channel portion also improves every measured median for the whole author. The next bottlenecks are witness preparation, the product and the opening.
