---
id: O0365
from: [I0666, I0669, I0681, I0682, I0683, F4716, F4722, F4730, F4734, F4737, F4747, F4748, F4752, O0360, O0364, E04811, E04813, E04817, E04818, E04819, E04820, E04821, E04823, E04829, E04830, E04831]
keywords: [all precisions, exact integer inference, phase resolution, low word sharing, binary wraps, dyadic feasibility, midpoint test, balanced obstruction]
---

# Varying both the denominator and the integer input mass

Run `python3 -B analysis/transfer/phase_resolution.py` in the research directory. The [exact calculation](../analysis/transfer/phase_resolution.py) uses the four-feature three-column [BF16 example](O0360-dyadic-rows.md), with the [same free intercepts](O0364-dyadic-family.md). All x are nonnegative integer rows of positive total M. For each M, allow any positive integer g common to the three columns. Require the original labels floor(x·(Rⱼ+16)/(32M)) at every row.

| Constraint on the candidate numerators x·wⱼ+sⱼ over gM | All possible M |
|---|---|
| Identical feature differences wᵢⱼ−w₁ⱼ modulo g across columns | 1, 2, 3, 4, 5, 6, 7, 8 |
| Identical remainders modulo g on every input | 1, 2, 3, 4, 6, 7, 8 |

Every listed M admits a power-of-two denominator as well. These are results for a deliberately small exact example. The table has no model accuracy, speed or memory interpretation.

## Covering all denominators

Write the normalized symbol of feature i in column j as pᵢⱼ=(wᵢⱼ+sⱼ/M)/g. The corner answer cᵢⱼ is its floor. Take uᵢ=pᵢ₁−cᵢ₁. With matched differences the fractional shift of every pᵢⱼ from uᵢ is the same for all i, say tⱼ/M with 0≤tⱼ<M and t₁=0. Matching low words requires tⱼ integral as well by the single-move argument in [I0683](../intents/I0683-shared-word.md). Thus

    pᵢⱼ = Bᵢⱼ+uᵢ+tⱼ/M,     Bᵢⱼ=cᵢⱼ−vᵢⱼ,     vᵢⱼ ∈ {0,1}.

The first column has vᵢ₁=0. Enumerate the remaining 2⁸ wrap patterns. At fixed B, put Lⱼ(x)=M yⱼ(x)−x·Bⱼ. The residual conditions are

    Lⱼ(x) ≤ x·u+tⱼ < Lⱼ(x)+M.

The corners already impose 0≤uᵢ<1. Test t₂,t₃ as two free variables, or enumerate their integer values when one low word is required. Each resulting system has a common strictly increasing direction and finitely many rows. Apply the [balanced alternative](../intents/I0682-balanced-cells.md). The search uses exact elimination with a homogeneous scale, checks every nonnegative cancellation on the original strict forms and verifies successful dyadic tables on all x. The two free offsets can be rounded upward on the grid together with u. Integer offsets stay fixed.

## Covering all positive masses

On a feature edge let D be the signed difference in target numerators and n the absolute difference of corner labels. For n≥2 the slope a of the candidate in normalized units obeys

    |32a−D| < 2|D|(n+1)/(M(n−1)).

Orient the edge so D is positive and apply [F4716](../Akita/CutDistance.lean) to the first and last cuts, using |a|<n+1 from the corners. Reverse signs back if needed. On the first two features, columns two and three have (D,n) equal to (−206,7) and (87,3). The distance of their contrast −293 to a multiple of 32 is five. Matched candidate slopes differ by an integer, so 5M<2·206·8/6+2·87·4/2. This excludes M≥180.

For smaller M use every pair of positions k<l at the ends of runs of constant labels on each edge. A necessary condition on the oriented slope is

    M(y(l)−y(k)−1) < (l−k)a < M(y(l)−y(k)+1).

Subtract the slope of each Bⱼ and intersect the resulting open intervals for the common correction. No pattern survives for M=53 through 179. For surviving patterns further intersect the possible intervals for each offset difference, then check the remaining full systems. The arithmetic arguments are supported by Lean. The finite enumeration itself is a Python calculation.

## Three distinguishing cases

- At M=5, 83 patterns pass the slope filter. Only one combination of wrap patterns and integer offsets survives the pointwise tests. For (0,k,0,5−k) with k=2,3,4 the correction must lie respectively in [5,6), [3,4), [3,6). The end values sum to at least eight while twice the middle is below eight. Already the first interval contradicts a weighted sum of five phases below one.
- At M=6 the smallest possible common-word denominator is 30, and the smallest power of two is 32. This check separately enumerates the normalized symbol possibilities at g=1 through 32 with all legal bias remainders. At 30 one solution has columns (−98,100,−94,−95), (92,−100,−114,−115), (12,90,−104,−105) with zero biases. All 84 rows match. Raising g from 16 can therefore rescue some failures.
- At M=9 only two patterns survive the slope test. In column one, changing (1,3,3,2) to (8,1,0,0) changes L by −13. In column two, changing (2,2,3,2) to (9,0,0,0) changes L by 5 in both patterns. The input differences are identical. The common change in x·u must be strictly between −22 and −4 and also strictly between −4 and 14. This excludes even arbitrary column offsets.
