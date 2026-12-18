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

## Finite minimax reduction for signed digits

[F4663–F4667](../Akita/CappedQuantizer.lean) apply this to real targets r and codes zᵢ=aᵢ+24bᵢ+576cᵢ under the common signed mass C. Use e=r−z. For 0<M≤U/2 the test for an affordable code and a real output bias with absolute error at most H on every input is as follows.

1. Take any two indices i,j, possibly the same. Take integers v,w between −576C and 576C. Form t=rᵢ−v and q=rⱼ−w. Keep t≥q. Set d=(t+q)/2 and α=(t−q)/2.
2. At these prices minimize Σuᵢ(|rᵢ−d−zᵢ|−α)⁺. In the [scalar paths](I0407-greedy-radius.md) at targets rᵢ−d the weighted reductions of this loss decrease with successive units. Repeatedly choose any largest weighted reduction. F4666 proves attainability. For equal caps F4665 also allows any ordinary least-squares optimum at the translated targets, independent of α.
3. Accept the pair if this minimum plus 2Mα is at most 2H. Existence of a passing pair is necessary and sufficient. For sufficiency take the midpoint of the actual extrema as the bias. For necessity take the two pivots of any successful code. Their decoded values are in the enumerated interval, and fitting a new code at those prices can only improve the bound.

F4662 reduces larger masses to the same width problem. If using an optimal bias for the complementary row, subtract that bias from u·e to get the bias for the original product. The enumeration is a finite reduction, potentially very large. When all caps are equal only i,j and v+w matter for the fitted code. One can evaluate its actual spread once per distinct d. For any winning pair this spread is at most the certified one.

The code budget counts the three signed places and no per-place restriction. This does not provide a free implementation of an output bias. For example with integer inputs and residuals on a fine grid of step 1/D, a midpoint requires at most step 1/(2D). A coarser implementation can change the achievable objective. No rounding accuracy, calibration transfer, hidden-state reachability, Akita opening cost or speedup is inferred from this criterion.
