---
id: I0750
from: [I0164, I0198, I0595, I0598, F0410, F3982, F3983, F3984, F3985, O0403, E05329]
keywords: [trace, product sumcheck, rank, mixed difference, two rounds, bandwidth, extension field, quartet]
---

# Can a signed trace avoid the first expanded fold entirely?

In the 4B reduction the first operand is still a signed 16-bit word and the second operand is a field coefficient. I0164 compresses two leaf messages with shared shifts. Here the coefficient already includes every range, rotation and jump contribution. The product is unweighted after this step. The active constraint is traffic through a 16 GiB coefficient allocation.

For a quartet a,b,c,d of pairs write p(x)=x₀x₁ and C(x,y)=p(y−x). Keep only the sums of

    p(a), p(b), p(c), C(a,b), C(c,d), C(a,c), C(b,d), p(d−c−b+a).

The first message is the sum of the first and third slots, followed by the sum of the fourth and fifth slots. Absorb both, draw r and use the [quadratic identity](../Akita/LowProjection.lean) twice on the remaining triples. Absorb the two results before drawing s. Both draws can still be adaptive. Overwrite the first half of the original allocation with the two-fold pairs by [the quartet permutation](../Akita/TraceLayout.lean). The other half is available for ordinary folds. A mixed signed difference is in [−131070,131070]. Do all differences after promotion.

These eight quantities and the known total span the needed bidegree array. Are they independent in a linear precomputation with arbitrary inputs? Additional structure in the coefficients or the source might remove some statistics. Consider separately whether a later fold can emit the next message while writing, and whether a warp can retain contiguous loads and stores. Compare identical transcripts and measured end-to-end time. No change of verifier or opening point is intended.
