---
id: I0714
from: [I0001, I0347, I0460, I0491, I0504, I0516, I0517, I0658, I0706, I0708, I0712, I0713, F3158, F3337, F3403, F3408, F3472, F5146, F5147, F5150, F5153, F5154, F5155, F5163, F5305, F5324, F5327, E03561, E04138, E05107, E05108, E05109]
keywords: [loose range, pooled energy, short projection, implicit direction, random subset, field lifting, conditional mass]
---

# Can two residual addresses suffice without any local direction range?

Fix the input and the two residual addresses before sampling. Their residual determines the current direction in the field. Recover only a loose integer bound initially, enough to lift the nearest-cell equation and preclude wrap in the aggregate energy. Could the same pooled guard then force the desired tight output radius?

The early [row divisibility](I0460-row-divisibility.md) and [loose range](I0491-short-rectangle.md) results motivate fresh short projections. The exact honest mass bound after the upper sign is 262656 per row. Compare independent binary coefficients with structured variants, including the integer work to compute honest answers and the cost of verifying the projection. Account for every range position. Treat a probability conditional on previously fixed data separately from any protocol-level security claim.

## Conditional lift

The [loose guard](../Akita/LooseGuard.lean) applies to the whole earlier scale interval. A charge below 2³² implies energy at most 4361814528 and absolute mass at most 2113409 by the integer chord at 2063. Those conditional bounds suffice for the upper score to lift. That equality recovers the actual radius before the previous proof of the second comparison is needed. The only raw shortness requirement on the scores is that the sum of unreduced charges is below P. For n rows the sufficient condition n·1024·B²<P works for an initial coordinate bound B. The source congruence also has to lift separately.

At n=40 even B=2·40·262656 fits. [The earlier filter](I0504-block-filter.md) gives exactly the conditional count required to test such a loose range. Before choosing the group size, check whether a modified residual layout can recover a small energy directly from the two slacks.

## A two-range solution

[The edge construction](I0715-edge-energy.md) removed the aggregate guard on the narrower scale band 536805376≤d≤1073610751, which still covers the full reference interval. It needs just a representative within 2²⁷−2 at each site before lifting the comparisons. Use [the joint product](I0716-joint-projection.md) with one binary word of length b per site. For each slot the integer y satisfies

```text
2y = Σᵢⱼ χᵢⱼ(2bitᵢⱼ−1) hᵢⱼ − p .
```

Here χ is any fixed pattern of signs and p is the parity of Σ h² fixed before the support bits. The honest correction is constant across slots. A false supplied shift also obeys the rejection count. [F3471](../Akita/CenteredLanes.lean) gives integer answers and F3473 applies after rewriting the signed read as a subset sum with a fixed offset. The [specialization](../Akita/BinaryCost.lean) gives cost 2⁻ᵇ for the supports. No random sign assumption is required.

At most 511 rows give |y|≤67108608, without any probabilistic overflow. For replies use two 14-bit words. With B and J from [the residual decoder](../Akita/EdgeAddress.lean) define H(u)=u−8191B(u) and L(u)=u−J(u)−1. Decode as 16382H(a)+L(b)−67108863. The [range proof](../Akita/ReplyAddress.lean) gives every integer from −67108863 through 67108862, so any two replies differ by at most 134217726. No new single-word functions are needed.

[The direct test](../Akita/DirectTrial.lean) has perfect completeness with the stated preconditions. It has conditional fixed-data error at most max(3/Q,2⁻ᵇ+1/Q). At Q=(2⁶⁴−59)² take b=127 for this local bound. For n rows of 1024 sites use 2048n residual ranges, 3n row-word ranges and 2b response ranges. The prebound center can be a single field element. Charge 1024nb independent bits, n+b+1 extension coefficients including τ, the curvature, responses and the linear correction on the jumps. A seed expansion needs a separate justification. No statement here assumes that fewer range positions alone will speed up the prover.

The number of rows in this sufficient test comes from the worst sum of absolute values. Consider selected signs to make use of the much smaller sum of squares, and factor the bit masks to reduce support randomness.
