---
id: I0334
from: [I0001, I0266, I0329, I0331, I0332, I0333, F2321, F2323, F2331, F2342, O0125, E02565, E02567, E02568]
keywords: [conflict graph, grouped channels, two-cell criterion, zero attention, nested masks, positive gain, clique cover, upper bound]
---

# Can any fitted functions certify two given cells simultaneously?

The [whole-head fit](../observations/O0125-axis-screen.md) left almost all zero exponentials explicit. Consider all possible fits in the same class. Let i,j and k,l be two cells, with integer budgets t=mᵢ−T and u=mₖ−T. Split the score into an arbitrary fixed set of groups. In each group let a,b,c,d denote the contributions to sᵢⱼ,sᵢₗ,sₖⱼ,sₖₗ respectively. An axis certificate gives two query and two key charges in each group, with sums bounding all four entries from above. The total charges on the diagonal cells must fit their own budgets.

## Sharp two-cell test

Define the gain in a group as max(0,b+c−a−d). For a dot product this is max(0,−⟨qᵢ−qₖ,kⱼ−kₗ⟩) in that group. Require

    r=t−Σa ≥ 0,    s=u−Σd ≥ 0,    Σ gain ≤ r+s.

Necessity follows by adding the better of the original and crossed assignments in each group. For sufficiency, split each gain h into an integer x and h−x with 0≤x≤h. Choose Σx=min(r,Σh). Assign query charges 0 and d+h−x−b, key charges a+x and b. The two diagonals now have charges a+x and d+h−x. Each cross is covered. Ties in input values can still use the least applicable charge as in [the shared-marginal argument](I0331-axis-couplings.md). Unspecified other positions may pay arbitrarily high charges. This is only a two-position feasibility statement. It does not prove that a set of pairwise compatible cells admits one common choice.

[F2347–F2350](../Akita/CellConflicts.lean) prove the test. The obstruction holds equally after a common positive scaling because both sides scale together. Grouping an original rotary pair permits arbitrary joint functions of its two values, including a change of basis that preserves the scaled group cost. Thus a failed test on the pairs rules out all choices of the scalar bases considered in [I0333](I0333-axis-screen.md). Interactions between different groups can change the result.

## From conflicts to an upper bound

Take cells with true zero label as vertices. Join any two failing the aggregate condition. A single certificate cannot omit two cells in one clique. A partition of the eligible cells into K cliques then bounds every omitted set by K. The same upper bound on one family applies even when parameters are selected after observing all scores. For a union of h separately fitted families each clique of size n allows at most min(n,h) omissions. This does not presume that the bound is attainable.

For fully general charges bounding every cross, the ordering alone forbids selecting two cells when both corresponding cross scores exceed their own thresholds. [F2351–F2352](../Akita/CellConflicts.lean) give the order and cardinality statements. If a proof only checks inequalities on live pairs, apply the conflict test only when the two crossed pairs are also live. A full-rectangle upper bound is stronger as a requirement than merely bounding the original diagonal positions.
