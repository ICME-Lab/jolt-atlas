---
id: I0286
from: [I0001, I0145, I0170, I0172, I0180, I0216, I0220, I0253, I0254, I0266, I0270, I0271, I0272, I0274, I0277, I0285, F0666, F0949, F0951, F1500, F1503, F1811, F1812, E02321, E02339, E02340, E02341, E02342, E02343]
keywords: [weighted lookup, Freivalds, one histogram, multiple functions, unit direction, exceptional key, paired leaf, Akita]
---

# What can one late vector certify about many functions of short keys?

In the [polynomial column argument](I0272-column-lookup.md), retaining one number from each requested function costs a degree that grows with the number of functions. Often the proof needs more than their sum. Consider checking the matrix of all weighted reads. The functions can be a nonlinear activation, a residue rule, a class, an optional mark or a combination of those. The cost depends on the alphabet and the number of functions. It need not include a committed vector per function or a separate count vector.

## Order of information

Take N occurrences of keys kᵢ, a common public alphabet D of size M and functions fₗ. Fix the keys, weights Wᵢⱼ and all statements to be tested before this reduction. They may depend on previously committed data or earlier reductions. Among the directions j=0,…,d require one g>0 with Wᵢg=1 everywhere. For each requested column l, specify every entry

    Aₗⱼ = Σᵢ fₗ(kᵢ) Wᵢⱼ.

Report unknown cross totals now. If only a linear combination is prescribed, check that combination and charge the other entries. One entry can be implicit through an earlier projected claim and a still hidden, fixed residual. For example if Y=A₁₀+R is required, use A₁₀=Y−R throughout. The prover must not get to choose R at the table draw.

1. Draw r₁,…,r_d independently in the proof field, taking r₀=1. Put μᵢ=Σⱼ rⱼWᵢⱼ. Bind one Akita vector C indexed by D, intended as Cₐ=Σᵢ:ₖᵢ₌ₐ μᵢ. Any separately represented bins must be bound here.
2. Draw two independent poles z after C. Demand nonzero denominators, both sums Σᵢ μᵢ/(z−kᵢ)=Σₐ Cₐ/(z−a) and, for all l, Σⱼ Aₗⱼ rⱼ=Σₐ Cₐ fₗ(a).
3. Only after both fraction roots and all column totals are fixed, apply [the direct table test](I0220-direct-bins.md) to every right side together. Form the coefficient from the function columns and both reciprocal columns on Boolean indices before interpolation. Carry the corresponding multiple of each residual uniformly through the padded table. A scalar R then arrives as R divided by the padded domain size. The endpoint needs a single linear read of C in addition to every carried term.

This uses the same weighted-lookup principle as [Logup*](https://opencryptology.org/2025/946) and [the earlier Q10 reduction](I0172-late-residues.md). The new application of [the Freivalds projection](https://www.cslib.io/cslib-frontier/CslibFrontier/Algorithms/Lean/Freivalds.html) is to a small matrix of cross totals at the boundary of the late Akita commitment.

## Ideal loss

Suppose N is below the characteristic. Choose one missing key before the projection if there is any. Its total weight is an affine form with nonzero coefficient on r_g. Otherwise select one erroneous matrix row. The difference on that row is a nonzero affine form as well. In either case cancellation costs at most 1/q where q is the field size. Outside this set any C satisfying all projected matrix equations has a nonzero residue discrepancy. For that fixed C the [two independent pole tests](I0216-two-points.md) cost at most (N+M−1)²/q² together. The resulting bound has no factor for the number of functions. This is conditional on exact continued checks. The fresh batching, reductions, honest pole hits, PCS binding, transcript conversion and validity of the previous projections are separate.

## A paired application

For the [deferred row](I0285-attention-rows.md), use functions δ for the optional mark and e for the exponential. Put the following weights on the two keys of every live pair.

| Key | Constant | x | r |
|---|---:|---:|---:|
| a | 0 | 0 | 1 |
| b | w | t | 1 |

Here t is the mark weight, including its gap, and w the exponential weight, including projected values. Require a total mark count H and projected mark value T. The two intended matrix rows are (u,T,H) and (Y−R,v,h). Before x,r send u=Σwδ(b), v=Σte(b), h=Σ(e(a)+e(b)). For instance with every mark on b and a single exceptional bin one tests

    C_marker     = u+xT+rH
    Σ Cₐ e(a)+R = Y+xv+rh.

An e(a) need not vanish. It only appears in the extra total h. The relations still require a valid interpretation of every exceptional key, genuine membership and earlier checks on marks. A dummy pair can instead use two public zero keys and zero weights, denominator z² and numerator zero, with zero excluded. Then count only live keys in the risk proof. If a dummy source is to be constrained, pay for its actual check.

Under the two-coefficient alternative, first draw ζ and fix the two unknowns u and v+ζh, then choose r=xζ. A false mark slope or a missing key can disappear at one ζ. Afterwards one of the affine equations can fail at all but one x. This uses one less message and another conditional field unit. Keep independent r,x as the main comparison.

## What the projection buys

In the example the extra three scalars take 48 bytes under a 16-byte field codec. The small table still needs two sums of public reciprocals and one late binding, up to 524288 signed words before padding for 65536 entries. Dense weight formation, intermediate fraction nodes and authenticating the endpoint are real costs. Arbitrary d functions with d application weights and one unit can require d(d+1) cross totals, including their target entries. Retaining only a few combinations or making many function columns expensive favors [the polynomial alternative](I0272-column-lookup.md).

[F1964–F1971](../Akita/AffineLookup.lean) prove the affine and rational bound, the paired projection, the pending scalar and the application sizes. See the [axiom checks](../../bench/akita-opening-chain/results/affine-lookup/axioms.log). The integer encodings and the cost of a single paired leaf still need their own analysis.
