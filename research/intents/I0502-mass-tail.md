---
id: I0502
from: [I0001, I0278, I0329, I0334, I0432, I0435, I0436, I0495, I0498, I0500, F1880, F1881, F1884, F1885, F1889, F1890, F2957, F2958, F2959, F3382, O0117, O0125, O0165, O0211, E02284, E02286, E03547, E03548, E03549]
keywords: [attention, zero tail, triangular margin, slack width, threshold, common mass, partial predecessor sum, r20]
---

# Does a shorter certificate for zero weights still matter with a common mass?

The [signed group energy](I0500-group-energy.md) uses twice the triangular number of a negated low integer. Apply the earlier [triangular block comparison](I0278-moment-tail.md) again to the [new mass rule](I0435-common-mass.md). There are two possible savings. A different choice of center can make the slack fit one 16-bit range. A different use of the predecessor can enlarge the zero plateau.

## Move to the first passing center

For an integer gap g and a zero threshold T put d=g−T. In a group of n>1, S=Σd and H(z)=z(z−1)/2. The margin is

    m(c)=H(−1−c)−Σ H(d−c)
        =1−Σ H(d)+c(S+1)−(n−1)c(c+1)/2.

At any integer c≥0, m(c)>0 implies every d≥0. The old maximum margin center floor((S+1)/(n−1)) decides feasibility when S≥0. To encode a successful test take the first nonnegative c with positive margin. If c=0 then m(c)≤1. Otherwise m(c−1)≤0, so m(c)≤S+1−(n−1)c. Consequently the slack w=m(c)−1 satisfies 0≤w≤S in either case. This can fit a single word even when m at its maximum needs two. [F3394–F3395](../Akita/MassTail.lean) establish the bound and existence. The center need not be unique or optimal for soundness.

The integer comparison uses F1885. One sufficient example for r20 uses squared norms ≤2²⁴ for each query and key, verified independently. Include at least one explicit nonzero predecessor in each row. With an explicit address below 2¹⁷, every other address relative to it differs by at most 2²⁵. With 0≤c<2¹⁸ and T≤27833, |d−c|≤2²⁶. Then 1024H(−2²⁶)+2³²−1<P and H(−1−c)<P. Require the slack to fit the chosen one or two words, all explicit addresses to be checked, and every omitted site to belong to the verified cover. A public center or a private authenticated center needs separate accounting.

## Drop only a predecessor contribution

In r20 the current integer label e(g) vanishes from g=27832 onward. The preceding label f(g) vanishes from 27833 onward. Let Z and Y denote the two sums. For interpolation K=1 use Z≤A and any authenticated lower bound L on Y such that A<L. The prescribed shift remains the first passing one, the portion is zero and the anchor adjustment is A−Z. Therefore only e enters the value product. Omitting the contribution of f on current zero sites makes the lower bound smaller. Each explicitly restored site at the boundary adds exactly one, so max(0,A+1−L) restorations suffice if available. On a failing row a simpler option is to use threshold 27833 throughout. See [F3396–F3398](../Akita/MassTail.lean) and [axioms](../../bench/akita-opening-chain/results/mass-tail/axioms.log). For K>1 both the interpolation and the residual may depend on Y.

## Decision

The [full input test](../observations/O0212-mass-tail.md) shows a narrow opportunity on this r20 archive. Most slacks shrink to one word, but the scores must still enter the extra quadratic test, with many small blocks and substantial public metadata. Prefer a construction which affects a larger fraction of all live sites. Revisit the endpoint rule where most outputs vanish or the center follows from preexisting public information.
