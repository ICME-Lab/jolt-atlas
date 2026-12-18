---
id: I0690
from: [I0097, I0267, I0268, I0545, I0657, I0658, I0676, I0684, I0689, F0247, F1737, F1749, F3669, F4503, E04871, E04878, E04879, E04880, E04881]
keywords: [complete sequence, Brown criterion, bounded multiplicities, subset sums, covering radius, weighted rounding, adjacent choices, interval stride]
---

# What is the exact residual of bounded independent integer choices?

Given nonnegative integer weights wᵢ and integer digits 0≤zᵢ≤uᵢ, ask for the least nonnegative integer D such that every integer in the full span [0,Σwᵢuᵢ] lies within D of a sum Σwᵢzᵢ. Include ties, zero weights, unused digits and an empty index set.

[Brown's criterion](https://www.fq.math.ca/Scanned/16-1/brown1.pdf#page=1) motivates the positive exact case. The [overlap theorem](../Akita/IntervalStride.lean) can extend an interval by a bounded number of translates. Test whether the same proof characterizes residuals for a finite grid. A form with signed weights and independently shifted digit intervals could balance a normalization moment without publishing more row data.

## Result

[F4824–F4826](../Akita/BoundedDigits.lean) give the exact criterion for D≥0. For every i with uᵢ>0 require

    wᵢ ≤ 2D+1 + Σ{wⱼuⱼ : wⱼ<wᵢ}.

Equal weights do not count for one another. If a weight fails, add D+1 to the total smaller span. A representation using only smaller weights is too low. Any positive use at this weight or higher overshoots. Conversely insert a largest weight last. The earlier interval extends by D on both sides. Its integer width covers the stride wᵢ, so F1749 gives the next gapless interval. No ordering is needed in the result.

[The signed transfer](../Akita/BalancedDigits.lean) takes integers hᵢ, xᵢ, p>0, U≥1 and T with |xᵢ|≤pU and Σhᵢxᵢ=pT. Give each |hᵢ| one binary choice. Under the criterion there is an integer vector u satisfying

    |uᵢ| ≤ U,    |p uᵢ−xᵢ| ≤ p,    |Σhᵢuᵢ−T| ≤ D.

Orient each bracket for xᵢ/p so that the larger product increases the sum by |hᵢ|. At the top use U−1 and U. This choice permits a one-step displacement even if the exact quotient is integral. The target lies between the two extreme sums, so the finite cover applies. One can always take D=⌊H/2⌋ for H≥max|hᵢ|. With D=0 the checked projection can be made exact. A failure of the criterion excludes some target in the span. A specific projection can still be attainable.
