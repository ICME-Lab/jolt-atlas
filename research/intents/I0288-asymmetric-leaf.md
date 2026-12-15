---
id: I0288
from: [I0001, I0152, I0154, I0156, I0194, I0216, I0220, I0253, I0254, I0266, I0270, I0271, I0272, I0274, I0276, I0277, I0284, I0285, I0286, I0287, F0721, F0722, F0731, F0734, F0757, F1472, F1479, F1497, F1833, F1857, F1956, F1957, F1967, F1974, E02339, E02344, E02345, E02354, E02355, E02356]
keywords: [paired fraction, one multiplication, affine weight, terminal observation, equality sumcheck, public numerator, gate product, causal maximum, Akita]
---

# When does a paired fraction cost just one product at its last level?

The [two-key attention rule](I0287-extremal-mark.md) and the [translated gate](I0271-qwen-translations.md) use two short reads but put all the weighted functions on the second key. The first key must still pass an authenticated range test. Can a single ordinary product suffice for the largest reduction of the joint weighted proof?

## A public first weight

Use [one histogram](I0286-affine-lookup.md), with weights r on key a and μ on key b. Both may vary by position. The former is public, usually the shared unit-direction challenge times a live mask. For pole z use A=z−a and B=z−b. The raw pair is D=AB, N=rB+μA. Exclude all zero denominators before interpreting the ratios. Under two [independent poles](I0216-two-points.md) the interpolated N needs no correction. The secant correction to D is public. Apply it to each incoming child with the right weights.

Bind both corrected sibling claims before a fresh l. At a Boolean position write

    D+lN = (A+lr)(B+lμ) − l²rμ.

This fixes the coefficient on D to one. It works for every l, including zero. Apply [F0757](../Akita/PairedTrees.lean) to any wrong fixed coordinate pair. Then use the known siblings for the first difference of the [normalized quadratic sumcheck](I0154-weighted-rounds.md). Its curvature uses only the product. At the first draw freeze the correction with the new first coordinate and the old remaining coordinates, giving weights y. Finish the product alone. The fixed term −l²Σ yᵢrᵢμᵢ passes through each subsequent equality round unchanged. Halving a pending scalar applies to an ordinary sum over both endpoints. Here the two endpoint weights sum to one.

Let x be the weights at the new terminal point, of mass one. Bind one claim a*=Σ xᵢaᵢ. With P=z−a*+lΣ xᵢrᵢ the remaining statement is

    Pz − P Σ xᵢbᵢ + Σ (Pl xᵢ − l² yᵢ rᵢ) μᵢ.

Check a* with fresh coefficients after it has been fixed. Products between public weights and private sources in this equation are taken at their original Boolean indices. This approach uses the same pair of folded arrays as one ordinary product, with a deferred linear combination of μ. It does not remove the cost of producing the two raw ratios or the earlier work of binding the histogram.

## Which continuation is left?

- For attention let μ=w+x₁(χ+a₀−a)+r, with a₀ the extreme first key, x₁ the earlier column challenge and w the projected exponential coefficient. The only gap is in b. The two projections of w have one combined coefficient on each value. Use the sum of two triangular scans before forming the three products of [the private row decomposition](I0285-attention-rows.md). The physical score uses only the x mask. Two value scans can cost more than retaining and folding a separate linear array. Check the crossover on the actual layout.
- For the Q10 gate let a be the signed up digit and b the packed translated argument with the low product digit. All functional weights on b are affine in a when the sparse corrections and input weights are public. In particular a coefficient n·a on the activation includes the multiplication by the up digit in this leaf. Both projections of μ go straight to the affine reader.
- The same statement applies to the [saturated variant](I0270-sparse-branches.md) with public corrections. A private routed selector in [the resident input check](I0254-packed-trace.md) changes the form. If a feature weight is pᵢ+(qᵢ+v rᵢ)aᵢ and v is a hidden row multiplier, transpose over features first. There remains one product of v with the projected up digit per row. Reduce this term together with the selector. All features in the row must actually share that multiplier.

## A restricted lower bound

Suppose both numerators depend on a common free variable Z, as u+cZ and v+dZ. For fixed l the homogeneous quadratic part of the mixed gate is

    AB+l(cZ B+dZ A) = XY−l²cd Z²,   X=A+lcZ,   Y=B+ldZ.

If l²cd≠0 no single linear observation pX+qY+rZ makes the residual affine on every fiber over an odd field. Its kernel contains a direction with nonzero quadratic part. Use (−r,0,p) if p≠0, (0,−r,q) if q≠0, otherwise (1,1,0). Taking the second difference in this direction rules out a single product plus affine terms, since the first factor would be constant on its own fibers. With c=0 one product suffices and a mixed second difference proves that an affine expression alone cannot suffice for free A and B.

The argument concerns one fixed projection, free variables and one gate. It leaves room for a different order of interaction, constrained data or extra terms sent before the draw. [F1990–F2002](../Akita/AsymmetricLeaf.lean) and the [axiom checks](../../bench/akita-opening-chain/results/asymmetric-leaf/axioms.log) cover the leaf, carry, continuations and local obstruction. A full comparison must still include interior fraction levels, preparation, physical padding, cross totals, challenge cuts and Akita openings.
