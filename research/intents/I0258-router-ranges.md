---
id: I0258
from: [I0001, I0026, I0228, I0239, I0245, I0250, I0254, I0256, I0257, F0634, F0639, F1632, F1637, F1649, F1650, F1666, O0082, O0103, E02106]
keywords: [Maverick, expert routing, first maximum, saturation, lookup padding, rounding, normalized denominator, sigmoid, Akita]
---

# Can spare product leaves certify the route and its scaled input?

The [reference](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#7-feed-forward) chooses the first maximum over 128 scores after clamping the high part and restoring the three low bits. A larger raw output can lose. For example 16,383 and 16,384 map to 16,383 and 16,376. The referenced model defines the high part on the full signed 16-bit interval. The measured Python implementation accepts a slightly smaller upper limit of 32,639. Cover both boundaries in the controls.

## Eight keys for each expert

Use the same committed wide rounded output W and seven address bits as the [packed trace](I0254-packed-trace.md). Add three values y, k, d in rows 256 to 639 of plane 122. Write L = W − 8y, R = 8k + L. For the selected address w and disclosed winning score v, set

    y + 32768, 32767 − y, k + 2047, 2047 − k,
    L, 7 − L, d, v − R − [i < w].

Prove membership of each key in [0,2¹⁷). Each complementary pair then has an unambiguous small sum. Check d² = (y − k)² and 2047d = k(y − k). When y ≠ k the sign of y − k forces the appropriate endpoint. Require Boolean address bits and R(w) = v as separate equations. The last key alone permits a fictitious inflated maximum. Check the range of v and use the pinned sigmoid table to obtain c in [0,65536]. Bind every v before either lookup pole.

The registered projection checks identify the router matrix product A. For 10 ≤ h ≤ 13 the earlier normalized low word b should satisfy 2^(17−h)(A + 2^(h−1)) = 2^17 W + b. Use the bound on A from the 5,120 bounded input entries, the derived bound on W and the low-word range to recover the integer rounding rule, including exact divisibility. Keep the same conditional projection assumption.

## Two keys for each selected input entry

Given normalized m in [−2047,2047], use xr + 2047 and 2 (c m + 32768 − 65536 xr). The first range lifts the selected input to an integer. The second range then identifies the rounded value, including negative ties. No assumption about an Akita limb independently being a 16-bit integer is needed. Proving the normalization that supplies m remains open. Use the actual c values on the time cube before interpolating. Applying the sigmoid to a non-Boolean terminal value would change the equation.

## Same two poles and same trace opening

On each odd layer, replace the first eleven of fourteen full padding roles in increasing logical order. Place the eight expert keys in one plane using the high three feature bits as an index. Place the five input and five remainder pieces in the following ten roles. Preserve all [paired exponents](I0250-complementary-lifts.md), including those of former padding roles. For a new key K with lift t, replace the dummy 1/t by (z − K)/t in both the denominator and the high correction. Their difference still contains exactly the old matrix projections. The new live mask affects the copy correction, count, histogram and two key passes. The old layout remains the model layout.

Require five new packed reads at a common low seven-bit point and fixed upper three bits. Read both original limbs at block 0 and the auxiliaries at blocks 2, 3 and 4. Embed the 128-row equations in block 0 of the feature sumcheck. Weight the two clamp equations, address bit tests and selected equality independently. Use the multilinear first-difference comparison between seven feature and seven address bits. Its time degree is at most seven. The winner term uses up to seven address factors, one value factor and a time selector. Keep all degree bounds within the previous three and ten. Bind the individual factors at the terminal and combine repeated plane reads additively.

## Tests and cost

Try the real 24 slots at 1,024 times in all 24 routed layers. Expose 49,152 additional score bytes per recipient plus measured message changes. Account for all live and reserved memory, additional work and any transfers. Check the proof against the fixed predictions, routes, both direct table comparisons, all count leaves, original matrix projection interface and independent recipients. The score disclosure is a cost. No additional trace commitment is budgeted. The embedding, local normalization, attention, gated nonlinearity, residual consistency, complete soundness and privacy remain distinct obligations.
