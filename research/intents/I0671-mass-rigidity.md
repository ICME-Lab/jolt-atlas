---
id: I0671
from: [I0001, I0432, I0435, I0658, I0661, I0668, I0669, I0670, F4523, F4581, F4583, F4585, F4587, F4591, O0360, O0361, E04685, E04743, E04749, E04750, E04751]
keywords: [quantization rigidity, rational crossing, mass resolution, weighted mean, threshold comparison, exact response, normalized coefficient]
---

# When does exact agreement force the original coefficients?

[The dyadic grid](../observations/O0360-dyadic-rows.md) can change every coefficient in one column while preserving its rounded responses at mass eight. [Larger masses](../observations/O0361-dyadic-masses.md) expose discrepancies. Determine whether the choice of a different structured grid can fix this. Seek a condition under which no change in the normalized column is possible.

Use integer vectors w,v and positive denominators d,e. Absorb the prescribed rounding offset into every coefficient. On a nonnegative integer row x of total M>0 compare floor((Σxᵢwᵢ)/(Md)) and floor((Σxᵢvᵢ)/(Me)). The target here is exact agreement on the full simplex. A weaker demand can permit more freedom.

If an integer threshold t is crossed on a segment i to j, its position in the first column is (td−wᵢ)/(wⱼ−wᵢ). The other position has a similar form. Compare these fractions without floating-point conversion. Is there a finite mass for which the discrete tests force their equality? Can two such thresholds force the normalized coefficients at both ends, and then at every other coordinate? Distinguish a constant answer and a binary boundary, especially when a maximum just touches a threshold.

## Answer

[F4595–F4602](../Akita/MassRigidity.lean) give the separation and a rigidity criterion. If a/p<b/q, the interval [a/p,b/q) contains a multiple of 1/M whenever

    p q ≤ M (bp−aq).

The witness is ceil(Ma/p)/M. In particular if M≥pq a common integer cut location forces identical fractions. The first inequality is often much stronger, as [the selected example](../observations/O0361-dyadic-masses.md) shows.

Suppose wₐ<t d and (t+1)d≤wᵦ for one integer t. Assume M≥(wⱼ−wᵢ)(vⱼ−vᵢ) for all i,j. Exact agreement on all mass-M inputs then holds iff

    e wᵢ = d vᵢ for every coordinate i.

The proof uses just segments from a and to b. The two crossings t and t+1 determine both endpoint values in normalized units. Crossing the first threshold against a known endpoint then determines every remaining value. The second threshold guarantees that the upper endpoint is strictly past the first one.

The density condition is sufficient. It depends on the proposed column. When only e is fixed, each corner response cᵢ restricts vᵢ to the e consecutive integers from ecᵢ to e(cᵢ+1)−1. This supplies a candidate-independent bound on the spans. With a constant response, any normalized coefficients in its bucket suffice. For two adjacent response values, positive rescaling about the single threshold can preserve the labels while changing coefficients, provided the values stay in the two buckets.

The conclusion identifies normalized coefficients after absorbing the bias. It does not distinguish a constant shift compensated by a change in bias. Neither sparsity of realized rows nor a nonzero tolerance is covered by the obstruction.
