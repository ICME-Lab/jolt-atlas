---
id: I0505
from: [I0001, I0146, I0147, I0161, I0491, I0492, I0500, I0501, I0504, F0669, F0670, F0672, F0673, F3323, F3338, F3339, F3340, F3341, F3342, F3343, F3344, O0005, O0007, O0204, E03495, E03561, E03566, E03567]
keywords: [full row energy, outlier channel, public high part, signed endpoint, sparse range, Q10, residual stream]
---

# Can the original row energy also check the state and every adjacent step?

The [loose bound](I0492-low-energy.md) permits a noncanonical low word before recomposition. Its earlier use required a second energy on the low words when any high correction was present. Large row energies need not be caused by many coordinates. On a concentrated row, charge a few contributions against the full energy already needed by the normalizer.

## First lift the full row

For X=L+65536H take |H|≤127 and |L|≤4·31473663 from [the rectangle](I0491-short-rectangle.md), [the disjoint projection](I0504-block-filter.md) or direct checks. Then |X|<2²⁷. In width 1024 the integer sum of squares is at most 1024(2²⁷−1)², strictly below P=2⁶⁴−59. Check the existing equation for S in the field and 0≤S≤2⁵⁶. This proves the true S before establishing the original signed bounds. Use each registered endpoint, including the embedding and the final pre-vocabulary state.

## Pair adjacent rows at the same position

Let X′,H′,L′,S′ denote the next row. Check the public bound |H′−H|≤127. Select a common set A of coordinates on both sides of the edge. On A enforce −32768≤L,L′<32768. Define

    b(h) = max(0,65536|h|−32768)
    T = S − Σⱼ∈A b(Hⱼ)²,     T′ = S′ − Σⱼ∈A b(H′ⱼ)².

Each subtracted term is a certified lower bound. On A both original signed bounds follow from [F0669–F0670](../Akita/Residue.lean). Outside A every coordinate is bounded in magnitude by its own remaining integer radius. Thus if

    floor(√T)+floor(√T′) ≤ 2²³−1

then both state magnitudes are at most 2²³ and every step magnitude is at most 2²³−1. Equivalently use nonnegative integer budgets k,l with k+l≤2²³−1, T<(k+1)² and T′<(l+1)². Reject a negative remainder. A full A needs no radius check. No estimate of the mean size of an untested coordinate enters the proof.

Start with the empty set. When necessary add positive-charge coordinates in decreasing combined charge, with ties by position, stopping at the first passing prefix. If that fails check everything. This is a deterministic policy using the existing public H,H′,S,S′. Deduplicate endpoints between adjacent edges. A privacy requirement on those public inputs changes the cost.

The resulting [integer implications](../Akita/EnergyGuard.lean) F3410–F3414 allow the original normalization argument with F3343–F3344. See [axioms](../../bench/akita-opening-chain/results/energy-guard/axioms.log). Every row in a chain of at least two states lies on an edge. This does not make an arbitrary low part canonical. For an update using the split itself, as on the corrected rows of [I0501](I0501-norm-history.md), enforce the remaining canonical words separately. The bound also depends on the assumed width. Changing the channel count can invalidate the first lift.

The [observed prefixes](../observations/O0217-energy-guard.md) needed at most one marked channel per edge. There is little reason to optimize the prefix search on this sample. Test the full accounting of the preliminary projection and how to check the public low endpoints in the existing reduction.
