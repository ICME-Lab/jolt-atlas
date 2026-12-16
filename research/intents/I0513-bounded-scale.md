---
id: I0513
from: [I0147, I0192, I0258, I0432, I0471, I0478, I0501, I0504, I0505, I0507, I0508, I0509, I0511, F1670, F3224, F3231, F3429, F3430, F3432, F3433, F3445, F3446, O0220, E03604, E03615]
keywords: [bounded scale, integer RMSNorm, floor multiplier, variable divisor, complementary endpoints, quadratic leaf, separable gain]
---

# How often can a separable normalizer keep the entire quotient test in one table?

[O0220](../observations/O0220-reverse-scale.md) found that almost every row requires a displacement with a separable numerator. The [two endpoints of a recurrent interval](I0511-diagonal-pair.md) allow a denominator below the common table size too. This changes which approximation of the reciprocal is useful. Compare the extra multiplicity and derivative work with the cost of authenticating and projecting displacements.

## Choose the denominator from below

Use [the original scale variables](I0509-reverse-scale.md). In a width-1024 row set B=65536, u=32, d=4S+4295, t=√d/(2u). Register G as the largest absolute integer gain of the current stage. Choose

    a = isqrt(floor((2uB)²/d))
    q = nearest(a t).

Use this pair if a>0 and uG≤96q. Otherwise recompute both quantities by the original ceiling rule. All root comparisons and ties are integer decisions. For the lower pair, at≤B<(a+1)t gives B/2<at≤B and hence B/2≤q≤B. A stage with G≤98304 automatically passes the second test. A high-energy row may still give a=0. The ceiling case has B≤q≤2²⁴ under the earlier hypotheses.

With Nⱼ=aXⱼgⱼ and Vⱼ=Xⱼgⱼ/t we have ‖N−qV‖₂≤uG/2≤48q. The absolute component bound q(32·196608+48) follows in advance. Nearest rounding Y with ties upward then gives ‖Y−V‖₂≤64. This uses certified S, integer gains and the [guarded quotient](I0508-guarded-update.md), including preliminary bounds on X and Y. The [energy check](I0505-energy-guard.md) and [joined range test](I0507-channel-join.md) have their own costs and hypotheses. No inference claim may depend on a particular physical split of X.

## One expression for short and long intervals

Write r=N+floor(q/2)−qY, w=min(B,q), 0≤j≤floor((q−1)/B), h=min(Bj,q−w). Check both y=r−h and w−1−y in the same B-entry dictionary. For q≤B both j and h vanish. For q≥B a valid r admits j=floor(r/B), and the complement is redundant. Given the lifted label, r is uniquely fixed by h and y. Even if several j are possible, no different Y is possible. Use the existing no-wrap bound on the field equation and lift the complementary inequality too. All public choices and key sources must bind before challenges.

For a common pole p, the two factors can share the same product leaf.

    4(p+y)(p+w−1−y) = (2p+w−1)²−(2y−w+1)².

Here 2y−w+1 = 2(aXg−qY)+2floor(q/2)−2h−w+1. The identity applies at Boolean sites in odd characteristic. A reduction on the product needs the square of the underlying polynomial inside the sum, not the square of its multilinear extension after evaluation. Charge both factors to the degree and counts when using both. A one-factor version on wide rows may require masks or a different terminal.

[F3454–F3458](../Akita/BoundedScale.lean) cover the lower choice, budget, label equivalence and product identity. See the [axiom check](../../bench/akita-opening-chain/results/bounded-scale/axioms.log).

The [same-input comparison](../observations/O0223-bounded-scale.md) includes a second compromise. Use nonadjacent coefficients whenever their certified denominator fits B and the ceiling rank-one rule otherwise. This avoids both a dense correction and a second factor at the expense of more public row projections. Test these choices with downstream propagation, and ultimately compare verified Akita work at equal coverage.

[Full r20 trajectories](../observations/O0231-scale-history.md) favor testing the rank switch as a one-label path. Every adaptive wide row can be attributed to the isolated first input in this panel. Lower leaves many short intervals to check. Mixed spends fewer index bits at the cost of nonseparable exceptional slopes. Keep all quality comparisons conditional on the supplied histories.

The [generation screen](../observations/O0238-shared-slopes.md) retained 661 eligible answers. Keep the rank switch as a fully propagated control for future changes to the normalization and projection.
