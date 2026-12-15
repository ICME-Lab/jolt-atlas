---
id: I0331
from: [I0001, I0266, I0329, I0330, F2321, F2323, F2324, F2329, F2330, E02551, E02556]
keywords: [attention, optimal transport, axis potentials, channel coupling, exact criterion, nonnegative measure, shared marginals, rational certificate]
---

# Which rectangles admit an additive certificate at all?

Fix the selected rows I, keys J, channels A, scaled costs cₐᵢⱼ and two budgets tᵢ,uⱼ. Consider [axis bounds](I0329-axis-bounds.md) on the full rectangle. For the attention application take tᵢ=C(mᵢ−T)−L and uⱼ=L. Permit unrestricted rational potentials.

## Exact alternative

The following are equivalent by [F2331–F2333](../Akita/AxisCouplings.lean).

1. There are rational fₐᵢ,gₐⱼ with cₐᵢⱼ≤fₐᵢ+gₐⱼ for every channel and cell, and with their channel sums at most tᵢ and uⱼ.
2. For every choice of nonnegative rational weights pᵢ,qⱼ and nonnegative arrays wₐᵢⱼ with Σⱼ wₐᵢⱼ=pᵢ and Σᵢ wₐᵢⱼ=qⱼ for every a,

       Σₐᵢⱼ wₐᵢⱼ cₐᵢⱼ ≤ Σᵢ pᵢ tᵢ + Σⱼ qⱼ uⱼ.

In one direction sum the inequalities. In the other direction apply the [finite rational alternative](I0330-rational-alternative.md) to the variables f and g. In a cancellation the coefficient of each fₐᵢ is pᵢ−Σⱼ wₐᵢⱼ. The coefficient of each gₐⱼ is qⱼ−Σᵢ wₐᵢⱼ. These are exactly the marginal equations.

For repeated channel values, use the least f among all occurrences of a given input, and likewise the least g. [F2334](../Akita/AxisCouplings.lean) shows that each minimum comes from a real occurrence. The two minimizing positions form a cell of the rectangle. When the cost depends only on channel values, the cell inequality still holds and neither budget increases. The table only needs to accept the admitted symbols. Prove their membership.

## What the obstruction means

With at least one channel the two measures have equal total mass. The term L therefore cancels. Clearing finite denominators turns a violated inequality into an integer multiset of rows and keys. Each channel couples copies of those lists in its own way. For scalar products the [sorted test](../Akita/AxisBounds.lean) is extremal with those fixed lists. One violating example rules out every pair of scalar potential tables in this basis. One passing example does not suffice because other choices of marginals remain.

The converse permits rescaling the integer problem. The denominators can make this unhelpful for proof in a fixed field. An efficient constructive bound for a chosen population, even one covering only part of the rectangle, has different value from an exact characterization of the entire feasible set. A basis change, a new grouping into channels, or a more selective mask changes the question.
