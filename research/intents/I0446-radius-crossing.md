---
id: I0446
from: [I0001, I0263, I0268, I0392, I0398, I0417, I0420, I0423, I0424, I0432, I0435, I0442, F1749, F2825, F2855, F2867, F2957, E00333, E00399, E02150, E03115, E03155, E03156, E03157, E03158, E03159, E03162]
keywords: [Gated DeltaNet, RMSNorm, radius crossing, direction quantization, integer threshold, pivot, deferred rounding, Akita]
---

# Can a recurrent read and its RMS normalization use one division per channel?

The [clock construction](I0423-window-radix.md) keeps the matrix virtual but still rounds every output read before the output norm. The target [hybrid models](I0392-qwen-targets.md) use a gated normalized read. When the unnormalized value has no other use, change the definition of the normalized vector itself. The innovation in the write path, the state evolution and output gating are separate. This freedom does not apply to an exact reproduction of the [Maverick square root](I0263-norm-sums.md).

The earlier Qwen3 fusions E00333 and E00399 kept the reciprocal and combined downstream roundings. Here the [adjacent threshold](I0435-common-mass.md) idea can also eliminate the raw squared radius, its square root and the reciprocal. Direct squaring of the raw read could require more than 120 bits. Only the energy of a short output is checked in the proposed relation.

## Unique crossing

Take a signed integer vector X with 128 raw read numerators and one positive epsilon coordinate. Let B=65536, q=B−1, R²=128·2048². Set

    dᵢ(t) = B³ − q floor((t+128−i)/129),   i = 0,…,128,
    zᵢ(t) = floor((Xᵢ+floor(dᵢ(t)/2))/dᵢ(t)),
    A(t) = Σᵢ zᵢ(t)².

Use t from 0 through 129(B²+B). Each step updates only i=t mod 129. At each row d=d₁₂₈(t) is the largest divisor and coordinates earlier than i use d−q. At the final row all divisors are B. Choose t with A(t)≤R²<A(t+1). Return the first 128 codes, interpreted at Q11, to the learned gain and gate. The last code is checked but discarded. The public coordinate order is part of the arithmetic.

The [checked results](../Akita/RadiusCrossing.lean) F3039–F3046 assume Σ Xᵢ²≤(5000000·2^40)² and X₁₂₈≥536871·2^26. Every signed code magnitude is nondecreasing as its divisor decreases, even at negative half ties. The initial row fits and the epsilon coordinate precludes the last row. This gives existence and uniqueness. At any passing row the largest divisor exceeds 1540000000, and each magnitude is at most 23170. At the crossing just one magnitude advances by exactly one, hence A(t)≥R²−46340.

## Proof and inference

A prover can binary search the progress index by exact integer comparisons. The verifier needs only the passing row, the pivot, and one extra division test at the pivot. Reconstruct A(t+1) from A(t) and the old and new pivot squares. Test the pivot index and d in their canonical range, including congruence, and the prescribed prefix selection. Charge range checks for z and both inequalities. The radius comparison must be lifted from the signed codes. The large input energy is a sufficient mathematical envelope to derive from the preceding computation, not an intended check by the verifier.

The denominator step q lets either neighboring divisor use the same [overlapping intervals](I0268-interval-stride.md) at two possible widths. The selector, product of a row divisor with a code, pivot read, norm and endpoint checks still have costs. A prefix indicator is easy when the pivot is public. A private pivot needs its own reduction. One extra scalar test per row is not free, and a naive full search can dominate witness generation.

## Current assessment

The crossing exists on the proposed envelope without an empirical absence-of-ties assumption. [Axiom inspection](../../bench/akita-opening-chain/results/radius-crossing/axioms.log) covers the integer selection. Establish the field lift and a comparison with the normalized real direction. Prove an admissible energy envelope on the actual recurrence. A projected value cap is a new restriction with a possible quality cost. Preserve upstream rounding errors and the change to epsilon in any end-to-end estimate. Compare with the most efficient uncoupled read and norm at matched accuracy. A shorter proof relation alone does not predict latency.

The [shared layout](I0447-radius-digits.md) now covers every permitted neighboring pair including the zero stride at the boundary. The [direction bound](I0448-radius-direction.md) is below 0.000303 RMS for the same augmented 128-channel read. The main unresolved issues are the value-energy requirement, overhead of finding and authenticating the pivot, and how recurrent and downstream errors affect quality. The narrower interval result has value even where this particular normalization rule turns out to be too costly.

The [pivot certificate](I0449-radius-pivot.md) gives the same output without an extra raw read. The [rescaled column proof](I0450-radius-envelope.md) supplies a sufficient value envelope from existing scalar checks, for example at g²T≤8192 on a monotone clock. This reduces the reason to tighten the input vector at every step. Longer horizons with high gain can still exceed the column allocation. Test the cost of finding the time and the effect of the altered normalization before selecting a layout.

The [channel Gram](I0520-wide-gram.md) also supports ordinary direct rounding with an energy far wider than the base field. Compare the price of communicating the row moments and choosing a common divisor against the pivot, including the change of numerical error.
