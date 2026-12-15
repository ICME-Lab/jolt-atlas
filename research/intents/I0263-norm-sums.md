---
id: I0263
from: [I0001, I0146, I0162, I0165, I0256, I0259, I0261, I0262, F0805, F0849, F0853, F1587, F1681, F1700, O0106, O0107, E02147, E02148, E02150]
keywords: [Maverick, RMSNorm, integer square root, sum of squares, 78-bit energy, reciprocal rounding, signed remainder, residual increment, Akita]
---

# Can two small sums authenticate a 78-bit norm in the current field?

The [integer norm](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#5-the-norm) uses the square root of the sum of 5,120 squares plus 53,687. That sum can exceed the diagnostic field characteristic. Its residue alone does not define a real integer norm. Compare [committing row digits](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L544-L578) and the [earlier Qwen study](I0165-norm-rows.md). On Maverick there are two rows per layer and token. Investigate sending two bounded integer labels for each row.

## Signed decomposition

Use the following three signed planes for each input to either norm.

    −16255 ≤ z ≤ 16255,   −32768 ≤ b ≤ 32767,   0 ≤ h ≤ 1235
    y = b + 54073 h − 33390077
    X = z + 16384 y

The two spacings are smaller than the widths covered by the digits below them. The permitted y range is [−33422845,33422845]. X should cover exactly [−547599908735,547599908735] including endpoints at which nearest rounding of y alone would fail. Encoding need not be unique.

For one row disclose Y = Σ y² and Δ = Σ X² − 2²⁸ Y. Require

    0 ≤ Y < 2⁵²,   |Δ| < 2⁶²,
    0 ≤ S = 2²⁸ Y + Δ,   S + 53687 < 2⁷⁸.

First verify the equality for Y modulo the prime. Its unreduced sum is at most 5120·33422845² < 2⁶³. Next check Δ modulo the prime. Its actual value is Σ(z² + 2¹⁵zy). Use |2¹⁵zy| ≤ 2²⁰z² + 2⁸y² and Σ z² < 2⁴¹ so that two admissible values cannot differ by the characteristic. For completeness derive the bound on Y for any honest row from 2²⁸Y ≤ 2S + 2Σz². Commit the state and bind both labels before drawing the weights used to check them. The energy checks sum over all features with no feature-point restriction.

## Norm and residual equations

Derive σ = isqrt(S + 53687) and Rc = floor((2ᴹ + floor(σ/2))/σ) from the labels using ordinary integers. Use M=44 only on the first input of layer zero, and 43 otherwise. The shift is 32. Check a typed pair (w,clip(w)) with −4160 ≤ w ≤ 4160 and two signed 16-bit digits for the centered 32-bit remainder of X Rc + 2³¹. Check the equations on a fresh feature and time projection including independent weights on the five feature pieces. The clamped value must be the one used in the matrix products. Account for the difference between folding a product and multiplying two folds.

Use the incoming state for the first row and the input of the feed-forward norm for the second. Their difference gives the attention projection increment. The next incoming state minus the second row gives the down increment via the [state connection](I0259-state-link.md). For layer 47 only the final position participates in the answer. Show exactly when the existing low-word equation suffices, even if the original signed limbs are treated only as field elements. Use available typed table entries to enforce clip(o)=o on all five attention output pieces. This supplies bounds for the O product but does not prove the causal attention rule.

## Measurement

Try 64 further occurrences per 2²⁰ feature-time cells. Use 60 for both states and four for attention bounds. Spend one of two unused Q/K/V roles for the fifth bound. Preserve the original model opening and the single trace opening per layer. Test width changes, clipping thresholds, extreme energies, public label substitutions, independent receipts, memory pressure and the cost of such disclosures. Determine whether the all-slot opening still fits with two trace sources in flight.
