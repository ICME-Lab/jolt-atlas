---
id: I0678
from: [I0001, I0409, I0432, I0435, I0666, I0673, I0674, I0676, I0677, F4559, F4616, F4617, F4618, F4648, F4655, E04774, E04775, E04776, E04777]
keywords: [nonnegative input, exact mass, capped row, robust projection, free bias, minimax quantization, translated weights, centered deviation]
---

# Can a public bias restore a sharp optimum on normalized nonnegative rows?

Take nonnegative integer x with Σx=M and xᵢ≤uᵢ, and a signed real column of errors e. A fixed public addition to a product can move every error by the same amount. For one column its least possible worst absolute error after the addition is half the difference between the largest and smallest feasible x·e. For the [signed projection result](I0677-projection-order.md) the sign symmetry fails. A translation of the reference column may recover something useful.

Let U=Σu. Passing to u−x preserves the width, so use m=min(M,U−M). Exclude the trivial m=0 initially. Try to prove the following identity for heterogeneous integer caps,

    max x·e − min x·e = min over real d and α≥0 of
        2m α + Σ uᵢ (|eᵢ−d|−α)⁺.

In the dual formula for the positive and negative extrema, the two active levels t,s should satisfy t+s≥0 for a suitable choice of prices. Take α=(t+s)/2 and d=(t−s)/2. With equal caps the expression uses the [simultaneous signed quantizer](I0676-universal-greedy.md) at a single translated target. Are there only finitely many candidate translations for a given coefficient budget? Does an integer or dyadic restriction on the correction change that conclusion?

The translation for choosing weights and the output bias for centering the range have different units. Count the cost and representability of the latter. The goal here is the raw projection before any nonlinear operation or final rounding. Equality of a rounded read requires a separate condition.

## Exact width

[F4656–F4662](../Akita/RangePrice.lean) prove the identity. Rank the real scores by the number of scores no larger than each. F4617 fills the integer row in descending rank. Let t be the smallest occupied score for the upper extremum and −s the largest occupied score for the lower extremum at mass m. If t<−s, at least one of the rows saturates every site. Both use a positive amount at the first pivot, contradicting 2m≤U. Thus α≥0. Adding their exact prices uses

    (eᵢ−t)⁺ + (−eᵢ−s)⁺ = (|eᵢ−d|−α)⁺.

Every other d and α≥0 gives an upper bound, by F4660. The two selected levels are entries of e, including ties. For m=0 only one input is possible and the width is zero. Heterogeneous caps may include zeros. No assumption of divisibility of m by a common cap is needed.

For a unit cap and k=m the expression is equivalently the minimum, over d, of the sum of the largest 2k absolute deviations. A median need not work. With e=(0,1,2,100,200) and k=1 the width is 200 but a median of 2 gives 296. The two extremes give d=100 and α=100, attaining 200. At k=2 the cutoff midpoint is 50.5 and the width is 299. The correction for the actual product uses the midrange of attainable sums, which for k=2 is (300+1)/2=150.5.
