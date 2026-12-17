---
id: I0564
from: [I0001, I0099, I0154, I0162, I0164, I0278, I0432, I0485, I0494, I0502, I0518, I0529, I0559, I0560, I0563, F1880, F1881, F1883, F1885, F1887, F1888, F3301, F3304, F3394, F3804, F3805, F3807, O0026, O0233, O0261, O0264, E03964, E03965, E03966]
keywords: [vocabulary projection, affine map, sparse correction, triangular number, quadratic sumcheck, signed score, ordered prefix, Akita]
---

# Can a fixed quadratic test accommodate sparse exceptions without an adaptive tree?

The [dyadic comparison](../observations/O0264-vocabulary-blocks.md) reaches short blocks exactly where a few scores are atypical. Preserve the full comparison and all original exceptions. Fix n consecutive IDs per block. Keep one slack per block and a public list of changes fixed before the randomness that tests it. Compare the price of this list, the number of coefficient tables, the sparse checks on true scores and the cost of one dense reduction.

## Move the operand, keep the threshold

Let r=L−W·q use the same strict common threshold on all IDs. For a public c in [0,65535] and H(x)=x(x−1)/2, check

    Σᵢ H(aᵢrᵢ−bᵢ−c)+w = H(−1−c)−1,   0≤w<2³².

For a positive integer a and nonnegative b, any negative r still contributes at least H(−1−c). Allow an arbitrary b in the certified signed interval at a designated site with r=v publicly bound. There require v≥0 or an exact comparison at the true tie-sensitive threshold or a declared leader with its true interval. This can use b=v−c. The true value of v is checked only where its public assertion is used. A positive a may move low positive r toward c without disclosing its value. A public map leaks information about the output. No claim about private inference follows.

The control uses a=1 and a common b₀≥0. The ideal repair of a site sets its cost to zero by b=r−c. If r≥c, this is legal without v. Otherwise include v. Among changes to this fixed expression, each repair can save at most its original nonnegative contribution. Replacing the k largest by zero is therefore optimal in count. The same selection principle applies to a finite alphabet if sorted by *saving* after optimizing each site separately. Count exact reads, location and symbol costs, including signs. An expensive value can be needed even when one change suffices.

## Terminal arithmetic

In an odd field put h=b+c and write the doubled moment as

    a² r² − a(2h+1)r + h(h+1).

Weight each block by the actual slack projection. Add the independently drawn linear combination of reported r−v on its support. Pre-bind the report, prove every r uses the same query and W, and retain the rest of the [ordered list check](I0560-policy-prefix.md). With a=1 the coefficient of r² is constant on the low ID axis. The linear coefficient can vary at every site, so ordinary low-bit rounds still have degree two. Handle the low bits before the block bits. For varying slopes allow degree three. Fold the three coefficient arrays and r independently. At the common endpoint recompute the coefficients from the default and sparse lists, and open the same r projection. Do not multiply folded a,b to obtain the fold of their product. The exact comparisons involving the original y remain separate.

The [weighted Gram](I0162-energy-window.md) and [early endpoints](I0164-product-leaves.md) suggest evaluating short integer leading terms in the first few rounds. When later combining projections take every sparse coefficient and cross term along. A legal sumcheck still needs fresh challenges after each message, the original binding and verification costs, integer lifts on the certified representative, padding rules and a complete error bound.

## Proposed comparison

Use the fixed scale 524288 and the shortest derived-cap prefix from [I0563](I0563-vocabulary-blocks.md). Start with n in {8,16,32,64,128}. Compare an exact public repair, a unit-slope discrete offset and a positive slope with discrete offset on the same full panel. Report words, exact reads, list entries and certificates. Before adopting a candidate, compare full proof work including the varying degree, prebinding, the joint Akita read and any public disclosure beyond the target.

[F3808–F3815](../Akita/VocabularyRepair.lean) and the [axiom audit](../../bench/akita-opening-chain/results/vocabulary-repair/axioms.log) establish a sufficient lift and rounding envelope, optimal count at fixed default with public zero-cost replacements, and the separate folds needed at the terminal. In the moment equation a negative b uses a bound report r=b+c. The direct predicate includes the actual comparison or the leader interval. These results assume the authenticated inputs and correct list, followed by the ordered read of F3807.

On [the full comparison](../observations/O0265-vocabulary-repair.md), the small slopes eliminate most of the equality reads while retaining the same two-word budget. The public coefficient list and the cubic term still matter. Use dyadic refinement and direct tests as controls.
