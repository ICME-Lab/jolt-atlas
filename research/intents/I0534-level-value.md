---
id: I0534
from: [I0001, I0272, I0432, I0435, I0436, I0481, I0521, I0523, I0529, I0532, I0533, F2966, F2967, F2969, F3287, F3523, F3574, F3577, F3579, F3580, F3584, O0195, O0235, O0242, E03728, E03729, E03733, E03735, E03743, E03744]
keywords: [causal attention, virtual value, output projection, total level, shared threshold, signed mass, integer envelope, weighted lookup]
---

# Can all V/O refinements use the same attention threshold?

[Removing the V rounding](I0481-virtual-value.md) previously made precision expensive at the output. Try [the total-level coefficient](I0532-level-product.md) before adding to the [common prefix](I0523-folded-prefix.md). Keep the original causal mask and a single threshold per query head. There is a conflict between an independently rounded table at every scale and a positive probability vector with the same shift. Allow signed coefficients at the coarser scales, where they only weight terms containing at least one matrix refinement.

## Mass bound

Let Rᵢ=2^(p+si) and eᵢ be cumulative columns at one adjusted integer gap. Compute the shift only at the finest scale Rᴸ using [the predecessor check](I0436-virtual-mass.md). Require a nonnegative fine row after diagonal completion. Check all coarser columns for nonnegativity before completion and for

    2 |r eᵢ − eᴸ| ≤ r,     r = Rᴸ/Rᵢ.

This is an integer test on the registered table. It holds for consistent nearest rounding with these integral ratios. The gap range, sentinel at zero, step inequality and the two short threshold slacks still need checking for the new scale and length. No such check is repeated at the coarse levels.

Let S be the visible keys other than the query itself. Complete each row by replacing the diagonal with Rᵢ−Σⱼ∈S eᵢ(gⱼ). After multiplying by r, the sum of absolute off-diagonal changes relative to the fine row is at most r|S|/2. The diagonal changes by minus the sum of the other changes. The total discrepancy in the normalized weights is therefore at most |S|/Rᵢ in L1. Consequently the completed coarse integer row has L1 mass at most Rᵢ+|S|. Use Rᴸ on the finest row. The argument includes a one-key row.

For each value digit in a physical head use a registered bound A on its unrounded projection for every key, including the query. Its weighted sum at level i is bounded by A times the corresponding mass bound. Multiply by absolute O digits and sum over lanes, mapped heads and digit triples with indices adding to L. Check the resulting per-output integer envelope, including the change of units, before using the prefix lift. Evaluate subexpressions with sufficient machine width. At equal V and O base exponents b and h=8 the unit relative to Q10 is 2^(2b+p+sL−2).

## One projected polynomial per occurrence

Write Eⱼ for the polynomial of the mass labels on key j, R for the polynomial of exact totals, Vⱼ for a vector of value polynomials, A for the query's V and O for a vector of projected output polynomials. Each input has degree at most L. Summing over all visible keys now including the query gives the polynomial

    R ⟨A,O⟩ + Σⱼ Eⱼ ⟨Vⱼ−A,O⟩.

Take coefficient L after projection. The diagonal contributes to the first term and the two threshold checks. For the latter include every visible gap. The single centered polynomial w=⟨Vⱼ−A,O⟩ has degree ≤2L even for 128 lanes. Include the suffix and query weights in this direction. Use w+C(u)+z^(2L+1)C(v) against z^(L+1)Eⱼ+C(fⱼ) with the fine predecessor fⱼ and the two slack directions u,v. The guarded reduction in F3580 still applies at m=2L+1. Pay for the separate constant term, coefficient message, terminal reductions and all registered model digits. Both Q/K and the declared gap must be bound.

[F3586–F3591](../Akita/LevelValue.lean) prove the signed bounds, centered expression, degree and column identity. [Axiom report](../../bench/akita-opening-chain/results/level-value/axioms.log). These deductions do not imply a quality or timing bound. Check both in the complete inference procedure.

In [the fixed-history comparison](../observations/O0248-level-history.md) reallocating two bits of mass to the V/O matrices reduced KL at E=26 and E=28. At E=24 the direct virtual configuration still lagged rounded V. Compare changes of the value representation on the complete trajectory before fixing this threshold scheme.
