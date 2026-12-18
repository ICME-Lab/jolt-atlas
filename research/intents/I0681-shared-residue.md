---
id: I0681
from: [I0001, I0435, I0661, I0666, I0668, I0669, I0670, I0671, I0678, F4527, F4579, F4585, F4595, F4602, F4667, O0360, O0361, E04752, E04779, E04801, E04802, E04803, E04804, E04805]
keywords: [output equivalence, affine quantization, shared residue, variable bias, mass rigidity, integer threshold, signed rounding, dyadic grid]
---

# When can one correction replace finer precision in every weight?

For a nonnegative integer row x of mass M>0, the target is floor(Σxᵢrᵢ/(Md)), with any fixed rounding offset included in r. At a coarser scale g, allow arbitrary integer coefficients w and a separate integer s. Require exact agreement with floor((Σxᵢwᵢ+s)/(Mg)) on the entire simplex. The pair (w,s) can be chosen again for each M.

[Two thresholds](I0671-mass-rigidity.md) can force exact equality of normalized symbols when s=0. What freedom remains with s arbitrary? Determine whether universal agreement for arbitrarily large M requires a single congruence class for g rᵢ modulo d. Seek a finite sufficient mass independent of w and s. For smaller masses compare grids with the same corner values, using the [BF16 example](../observations/O0360-dyadic-rows.md). Compare the optimum before rounding to the set preserving every rounded response.

Here universal refers to the input simplex. No distributional or downstream quality guarantee is assumed.

## The large-mass criterion

Let x and y be the smallest and largest entries of r. Assume there is an integer t with x<td and (t+1)d≤y. Put D=y−x and K=g(⌊y/d⌋−⌊x/d⌋+1). At any M≥2dDK there is an exact candidate precisely when

    d divides g(rᵢ−x) for every i.

Equivalently, all g rᵢ have one residue modulo d. If the condition holds, the same weights work at every positive mass, with the intercept determined by the mass. If it fails, even independently fitting all parameters at each mass cannot give universal agreement at arbitrarily large masses.

For construction choose h to be the common remainder. Set wᵢ=(g rᵢ−h)/d, s=⌊Mh/d⌋. The term M h appears once because the total mass is fixed. By nested Euclidean division, replacing it by the indicated integer correction is exact even for signed numerators. The same works for any common residual h, including a negative one. With d=32 and g=16 the condition is that every symbol have the same parity. This covers a column of all odd weights even though none of them individually halves to an integer.

The hypothesis rules out a constant label and a lone threshold. At one threshold a rescaling about it may be invisible. This proof is about one fixed coarsening ratio, the complete simplex and the observable signed quotient. It gives no analogous necessity for a nonzero tolerance, for a restricted set of rows, or for a finer grid chosen as M grows.

## Why a free bias does not hide the slope

[The cut estimate](../Akita/CutDistance.lean) uses an arbitrary edge with target endpoints x,y and candidate endpoints u,v. Write D=y−x and V=v−u. If x<td≤y and every mass-M test on the edge agrees, V is positive and

    |D(M(tg−u)−s) − M(td−x)V| < DV.

Indeed the target cut (td−x)/D and the candidate cut (M(tg−u)−s)/(MV) cannot be separated by a multiple of 1/M. Apply F4595 in both orders. For two cuts t<j the intercept cancels, giving

    M(j−t) |gD−dV| < 2DV.

These inequalities often exclude a candidate far below the generic cutoff. For example if gD/d is nonintegral and two cuts exist on this edge, maximize the implied bound over the finite possible integer spans V. The result excludes *all* affine candidates beyond it.

[The anchor proof](../Akita/AnchoredSlope.lean) first takes the two extreme coordinates. Their residuals hᵢ=g rᵢ−d wᵢ agree at M≥2DV by the slope inequality, and their common h satisfies |Mh−ds|<dV. For any other coordinate use a crossing of t to the opposite endpoint. The chosen anchor lies strictly off the cut, since the first crossing is strictly inside the extreme edge. Write D′,V′ for the new positive spans, E for the signed determinant inside the first absolute value on that edge, z for its anchor and Δ for the difference in residuals in increasing coordinate-value order. Then

    dE − D′(Mh−ds) = M(td−z) Δ.

The absolute value of the left side is strictly below dD′(V+V′). Since td−z is a nonzero integer, the cutoff forces Δ=0.

[The full criterion](../Akita/FreeBias.lean) bounds V and V′ without knowing the candidate. At a corner, wᵢ+⌊s/M⌋ is one of the g consecutive integers starting at g⌊rᵢ/d⌋. All positive candidate spans are therefore strictly below K. This completes the target-only bound. The [finite comparison](../observations/O0364-dyadic-family.md) uses the stronger edge inequalities and exact integer enumeration.
