---
id: I0710
from: [I0001, I0282, I0359, I0658, I0709, F1917, F1918, F2483, F2486, F5194, F5201, F5202, F5205, F5210, F5220, E05052, E05053, E05054, E05055, E05057]
keywords: [degree lower bound, polynomial weights, reflected divisors, central trinomial coefficient, paired gains, factored quadratics, single product]
---

# How many paired rows can one product separate at total degree D?

[The transfer from signs](I0709-paired-scores.md) gives total degree 28 for 8191 pairs and the shared scalar. Is there a better choice of weights? [F1918](../Akita/SelectorSize.lean) counts monomials when all coefficients can be chosen freely. The single product restricts their joint choice.

Consider a polynomial linear combination of the two gains h(2y−h), k(2y−k) in each row and the pooled h². Its weights αᵢ,βᵢ,M have total degree at most D. Require that no nonzero vector of formal errors vanishes identically after taking this combination. Assume the homogeneous quadratic part at every cell is the product of two linear forms. The variables y,h,k are arbitrary. No dependency on a specific set of normalized rows is used.

A candidate bound is 2N+1≤T(D), where N is the row count and T(D) is the number of balanced words of length D with symbols −1,0,1. This is the [central trinomial coefficient](https://mathworld.wolfram.com/CentralTrinomialCoefficient.html). Look for a proof by extracting one prime factor at a time from a common square. The number of polynomial variables should not enter the bound.

## Bound

[F5242](../Akita/ScoreLimit.lean) proves the inequality over every field of characteristic different from two. In particular 4477 through 12826 pairs need D≥11. The [recurrence](../Akita/SignedCount.lean) gives T(10)=8953 and T(11)=25653. Both 8153 and 8191 rows lie in this interval.

* A nonzero weight β is necessary in each row. Otherwise a unit error on that second gain disappears. In [F5221–F5223](../Akita/ScoreCone.lean), the product has zero coefficient on y². At h=0,k=1 the value changes with y. At h=β,k=−α it is constant, which forces that constant to vanish. Thus β(M−α)=α².
* Set U=α−M and V=−β−α−M. Then UV=M². The change from α,β,M to U,V,M preserves the degree budget and linear independence including the one common M. See [F5236–F5239](../Akita/ScoreWeights.lean) and [F5240–F5241](../Akita/ScoreLimit.lean).
* [F5235](../Akita/SquareCapacity.lean) bounds even the number of projectively distinct U in UV=M² subject to deg U≤D+j, deg V≤D−j. For M a unit there is at most one class. Otherwise [remove a prime](../Akita/SquareSplit.lean) from M, distributing both copies between U and V. Giving b copies to U leaves budget D−1 and offset j+1−b because the prime has positive degree. Cancelling the same factor within a branch preserves distinctness. Summing the three bounds counts signed words of sum j. This allows repeated and nonlinear factors of M.
* Apply the bound with j=0 to all Uᵢ, all Vᵢ and M itself, using their reflected partners. Independence guarantees distinctness.

The result concerns fixed errors with no dependencies, polynomial weights and a product of linear forms per cell. It does not preclude a different set of equations, a promise on the errors or a test using other operations. A degree bound alone does not order tests by actual probability of missed errors on every finite sampling set. The next question is whether the ternary count can be attained including the common centre.
