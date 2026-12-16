---
id: I0498
from: [I0001, I0327, I0328, I0340, I0341, I0342, I0406, I0426, I0427, I0432, I0495, F2309, F2310, F2903, F3362, F3363, E03049, E03098, E03510, E03533, E03535, E03536]
keywords: [zero plateau, exact displacement, heterogeneous attention, overflow, group17p10, shifted address, compatibility]
---

# Does exceeding a score alphabet require changing the prediction?

The 17-bit direct screen rejects some correct group17p10 answers. An earlier [displacement method](I0327-direct-gaps.md) moves any far-tail gap to another exact zero. Apply it to each of the [six functions](I0426-unit-columns.md) and use [partial mask sharing](I0495-mean-patterns.md) to test whether a single correction can serve many positions.

For every live score let g be its nonnegative gap to the row maximum. Its type i has an integer table eᵢ, positive up to Tᵢ−1 and zero forever after that. Use a width B. A displacement d is legal when 0≤d≤g, x=g−d<B and either d=0 or x≥Tᵢ. Then eᵢ(x)=eᵢ(g), and x=0 iff g=0. This preserves all ties, every mass, weighted mean and later computation with the same inputs.

## Two choices

For G≥B and a positive common displacement L, {0,L} covers [0,G] on every type exactly when

    G−B+1 ≤ L ≤ B−maxᵢ Tᵢ .

The lower constraint follows at G and the upper at B. Hence the smallest width is floor((G+maxᵢ Tᵢ)/2)+1. This is the minimum for a contiguous alphabet and one common positive displacement over the entire interval. At a fixed B, taking the lower endpoint of the L interval keeps every displacement assignment available at a larger admissible L. Each overflow forces a one, g<Tᵢ+L forces a zero and any other gap allows either bit. A bit vector can be shared exactly when no column forces both.

For a group with a peak H≥B and no prescribed L, one displacement for every member exists exactly when g≥Tᵢ+H−B+1 throughout the group. If H<B use zero. [F3376–F3381](../Akita/PlateauRepair.lean) cover the interval and group claims. [Axioms](../../bench/akita-opening-chain/results/plateau-repair/axioms.log) were checked for every statement.

## Verification boundary

The gap envelope selects an honest encoding. Bind the displacement description and row references before the tests. Enforce the virtual table address m−score−d, check a zero label on every displaced site through the bounded nonnegative sum and require a nonzero product of per-row zero counts. The integer score-difference bound, displacement bound, sum bound and row cardinality in [F2903](../Akita/UnitColumns.lean) are still required. They recover the true maxima and the original labels from a successful check even if a prover chooses an unexpected representation. For larger envelopes allow more displacements as in F2309 or widen the alphabet, accounting for the new costs.

What is the distribution of the required positions on entire histories? A public list reveals some score information. A hidden map needs its own binding and consistency checks. Price the sparse list and shared-bit descriptions before changing the proof. Keep the predeclared direct quality screen and report this subsequent proof change separately.
