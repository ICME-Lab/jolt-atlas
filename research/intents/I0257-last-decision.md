---
id: I0257
from: [I0001, I0085, I0142, I0254, I0256, F0638, F0639, F0897, F1654, O0100, O0102, E02098]
keywords: [Maverick, greedy decoding, final projection, first maximum, integer argmax, vocabulary head, bit decomposition, Akita]
---

# Can the last trace opening also check the returned token?

[O0100](../observations/O0100-live-trace.md) leaves two trusted evaluations per slot. One is the head's weighted sum of unrounded logits, the other the projection of its input. The [reference](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#8-embedding-head-and-output) selects the first maximum among 202,048 logits. Keep the input to this operation explicit. Its link to the last normalized state remains a separate obligation.

## Integer condition

Use the [unrounded first maximum](I0142-roomy.md). For candidate w and its disclosed signed integer score v recover logit i as

    v − [i < w] − [i ≠ w] Gᵢ.

This forces the selected logit to equal v and excludes ties at all earlier positions. With 5,120 inputs in the symmetric 12-bit clamp and model entries in −4,096 to 4,095, both the score and each logit have absolute value at most 5,120 · 2,047 · 4,096. Check v against that bound. Each valid gap lies in [0,2³⁷). Prove bitness for all 37 digits, including unused padding, and recover the signed input as the difference of two 11-bit nonnegative numbers. No uniqueness of the two parts is required.

## Binding and timing

Compute the head after the last layer's inference but before sealing its trace. Commit the gap and input planes in the same Akita group. Keep the ordinary occurrence and early input flow. Bind the public token and its score to the last local history before drawing the head row and tag weights. Bind the entire head reduction, including its input and the previous projections, before drawing final trace mixture coefficients.

Use the head's public term minus its proposed evaluation as one linear constraint on gaps and the proposed input as a second linear constraint. Absorb them into the final feature and time sumcheck with a fresh random bit test. The row weights for the 198 independent tags use the existing ten-bit equality point. The last block has 320 live rows. Remove the winner's term from the gap coefficients and impose the strict prefix in the public constant. Fold all masks with the corresponding public weights on the cube. Pad the final input to 8,192 positions.

Pack the 37 vocabulary planes and 22 input planes consecutively in ten additional 1,024 by 1,024 planes. A uniform 215-polynomial layout fits 24 slots with eight spare planes. Measure the cost of keeping this shape on earlier layers. A separate schedule for the tail may save work if this padding is substantial.

## What would count as progress?

Check all 24 decisions independently with no trusted trace evaluations. Require a pinned token and public request order. Preserve the single registered model opening and 48 trace proofs. Charge the score and side data and test false IDs and ties. This would certify the first maximum of the head applied to a bounded committed vector under the projection checks. It would leave the connection of that vector to the requested inference, the other local integer equations and transcript security to be established.
