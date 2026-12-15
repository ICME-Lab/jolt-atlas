---
id: I0289
from: [I0001, I0152, I0154, I0156, I0194, I0201, I0216, I0221, I0266, I0272, I0276, I0286, I0288, F0731, F0734, F0738, F0757, F1226, F1228, F1851, F1992, F2001, E02246, E02354, E02355, E02357, E02358, E02360]
keywords: [fraction tree, projected product, raw endpoint, Karatsuba, equality sumcheck, cost comparison, bilinear rank]
---

# Should every interior fraction use a single product too?

The [last paired transition](I0288-asymmetric-leaf.md) benefits from one public numerator. Further up the tree both numerators and denominators are private. The [cross-term idea](I0276-grouped-address.md) allows another message before the new coefficient. Check whether it removes enough work to justify its use in a proof of integer inference.

## A different message order

Given the children u/A and v/B form D=AB, N=uB+vA, T=uv. On the upward pass compute all three with the products AB, uv and (A+u)(B+v) and two subtractions. As in [the direct descent](I0201-direct-edges.md), keep each incoming sibling at the previous suffix. Bind a third field element for each, namely the projection of T at this suffix, before drawing t. Using the same t at both siblings, check

    D+tN+t²T = (A+tu)(B+tv).

All products on the left are projected after forming them on the Boolean suffix. Run an ordinary weighted product reduction on the right. At its terminal check the two mixed reads against the original raw coordinates before accepting them as the next claims. A new projection coefficient requires both raw coordinates of each child. The previous mixed value alone does not specify them.

If any fixed primary coordinate is false, the polynomial discrepancy for that sibling is nonzero for any fixed T. The loss is at most 2/q, followed by [2d/q](I0194-endpoint-risk.md) for d positive weighted rounds. The original bound was (1+2d)/q. Choosing T after t allows a false claimed pair to pass for every nonzero t. The modified proof binds up to two extra fields per level. It needs no new random coordinate in this comparison.

## A multiplication count

Let N=2m=2ᵈ now denote the number of parents. Use a materialized arithmetic schedule with one field multiplication for each binary fold of one array and one for each weighting by the public equality vector. Count separately the precomputation of public weights, public inversions, one-scalar updates and communication. For either rank, the [known endpoints](I0154-weighted-rounds.md) make the first difference available. At each subsequent round a single endpoint and the curvature suffice. With incoming S=(1−x)a+xb compute (S−a)/x if x≠0 and b−S otherwise.

| Products | Direct | With T |
|---|---:|---:|
| Transform operands | 2m | 4m |
| Project stored T | 0 | 2m |
| First m pairs including folds | 7m | 4m |
| All remaining m−1 pairs | 10(m−1) | 6(m−1) |
| Recover unmixed child coordinates | 1 | 4m |
| Total | 19m−9 | 20m−6 |

The direct projection is N_raw+tD=uB+A(v+tB). One mixed array suffices, and one subtraction after multiplying the denominator by t recovers v. Curvature at rank two needs two products and a weighting, plus four folds. Each later pair adds another two products and a weighting for the endpoint. For the alternative, pre-mix both operands and recover u,v separately by dot products at the terminal. The table charges the dot products and assumes the earlier T values have been stored. Discarding T and recomputing it can raise this cost. Either scheme could use another treatment of public weights.

The rank-one rounds cost 10m−6 alone. For an arithmetic improvement in this schedule their three surrounding costs must total strictly less than 9m−3. Here they total 10m. Keep the direct interior projection as the comparison and reserve the asymmetric construction for the leaf. This decision can change with a cheaper reconstruction, different memory limits or a longer product cut. Peak storage includes every retained input even when it is no longer folded. This is a count under one policy, with no elapsed time inference.

[F2003–F2011](../Akita/ProjectedFractions.lean) cover the projections, an adaptive one-level error bound, the late choice counterexample, endpoint formulas and arithmetic ledger. See [the axiom reports](../../bench/akita-opening-chain/results/projected-fractions/axioms.log).
