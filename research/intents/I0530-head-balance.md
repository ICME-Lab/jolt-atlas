---
id: I0530
from: [I0001, I0412, I0432, I0474, I0476, I0478, I0523, I0527, I0528, F3550, F3553, O0190, O0239, E03719, E03720, E03721, E03722, E03726]
keywords: [rotary embedding, raw head, normalized scores, registration, coefficient rounding, second moment, weight exponent, gain folding, signed powers]
---

# Can a registered choice of exponent pay for a shorter normalized rotation?

The [paired rotation](I0528-oblique-pair.md) lost much more to rounding its coefficients than to the change in the joint decisions on [p1001](../observations/O0239-oblique-pair.md). The layers with high weight errors and those with high coefficient errors differ. Shift the raw exponent v per head using only registered weights, leaving the short remainder proof unchanged. Retain the former [32-bit head](I0476-head-cells.md) as a control.

## A cost in squared output units

Let W be one BF16 projection head including the folded input gain, H a [quantized direction](I0523-folded-prefix.md) at h fractional bits and Wᵢ the integer registered matrix. Write X=2^(−h)H, W′=2^(h−v)Wᵢ, e=W′−W and S=‖W‖²_F+4295/2²⁵. Ignore the change in the radial denominator and set the normalized input second moment to the identity. For phase codes satisfying c²+s²=256² exactly and output gains gⱼ before phase rotation, the mean squared error due to the weight change, summed over a head, is

    A(v) = Σⱼ gⱼ² ‖eⱼ‖² / (8S).

This uses the 2¹⁹ in the squared normalization denominator. A varying phase with fixed radius is fine. Actual Q8 sine and cosine can change the radius.

For q=65437 consider one coefficient pair. If a row of the slope matrix suffers independent centered rounding errors with second moment 1/12, its raw projection error at fixed (x,y) has second moment V=(x²+y²)/12. Here x,y are entries of WᵢH. Take zero covariance between the two error rows. The inverse map uses the adjugate with diagonal 256 and off-diagonal 11,9, scaled by 1/q². Applying it adds V(2·256²+11²+9²)/q⁴ to squared error in expectation, for any fixed prior error. Under the same input model the head total increment is

    C(v) = 4ᵛ ‖W′‖²_F (2·256²+11²+9²)/(12q⁴).

[Lean](../Akita/HeadBalance.lean) proves the two moment identities, the conditional error sum, the raw scale and the monotone penalty tradeoff. See the [axiom audit](../../bench/akita-opening-chain/results/head-balance/axioms.log). A fixed covariance other than identity would replace squared row norms by the corresponding quadratic forms. These conditional statements give a hypothesis to test. No sample independence of the registered model is known.

## Registration decision

At h=8 or 10 select v in 16,…,26 with the [four-step Gram bound](I0478-gram-cap.md) and ‖e‖_F<0.1‖W‖_F. Evaluate the matrix with the projection's column shifts before extracting a head. Minimize A+βC and also test freezing the norm in C at ‖W‖_F. This prevents a smaller rounded matrix from receiving an artificial discount. Use β=1 for dense coefficients and β=8 as a heuristic for a sum of signed powers. Scaling up the price of C can only decrease the selected C and increase A weakly over the same feasible candidates. The proxy does not bound the actual quality cost of a deterministic rule, including the simpler dyadic representation.

Compare the [full local screen](../../bench/akita-opening-chain/research/head-balance/README.md) with independent nearest outputs and the earlier shaped calculation. To earn a change of arithmetic, price the scale lookup, the return of multiple coefficients, the registration of different shifts at a common model opening, and any remaining early digits. Verify prediction quality separately on complete histories.

[O0241](../observations/O0241-head-balance.md) supports this trade at h=8. Both norm choices agree exactly on these registrations. Keep the adaptive 24-bit shifted candidate and fixed 32-bit control for the next trajectory comparison. A cheaper proof of dense coefficients or a wider gap in propagated quality could justify revisiting dense registration.
