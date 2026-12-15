---
id: I0332
from: [I0001, I0125, I0184, I0266, I0329, I0331, F2320, F2321, F2324, F2333, F2334, E02558, E02559]
keywords: [integer optimal transport, discrete conjugate, sorted matching, scale two, interpolation, staircase, quantized attention, prime64]
---

# Can an empirical distribution give short integer certificates directly?

The [rational criterion](I0331-axis-couplings.md) decides existence in principle. A more practical question fixes one population and asks for the tightest sum of charges on that population. This gives a possible upper bound for every pair and a lower bound on the sum for any competing scalar potentials. Use equally long lists of signed scalar values xᵢ and yᵢ in nondecreasing order independently per channel.

## Integer construction

    f₀ = 0
    fᵢ₊₁ = fᵢ + (xᵢ₊₁−xᵢ)(yᵢ+yᵢ₊₁)
    gᵢ = 2xᵢyᵢ − fᵢ.

Extend a finite nonempty list by repeating its last element for the formal argument. Between any two indices i≤j the increment fⱼ−fᵢ is between 2yᵢ(xⱼ−xᵢ) and 2yⱼ(xⱼ−xᵢ). Hence fᵢ+gⱼ≥2xᵢyⱼ for every pairing. Ties on an axis receive the same charge. Equality on the matched diagonal minimizes the sum of charges for these lists, since adding up just the matched constraints gives that lower bound. [F2335–F2338](../Akita/SortedAxes.lean) verify the construction. Equal total mass does not imply equal usefulness on different causal rows. A different distribution can favor different omissions.

There is no need to trust the sorting of a private proof input. A public family can use entirely different ordered knots. Validate the upper bound on the public domain. For x between two knots extend f with the slope yᵢ+yᵢ₊₁. Take g(y) as the maximum of 2xᵢy−fᵢ over the public knots. [F2339](../Akita/SortedAxes.lean) ensures each segment works for every y, including when its endpoints coincide. Require membership of x in a covered segment and authenticate both evaluated functions. A private sorting or interpolation assertion without those checks is insufficient.

## Integer limits

With |x|≤X, |y|≤Y the matched functions have |f|≤4XY and |g|≤6XY. Under the [signed Q10 limits](I0125-exact-attention.md), allow a sum and difference pair before the construction. The transformed channel magnitude is at most 2²⁴ and 4 times the original score is bounded by the two sums. For 128 channels, |m|≤2⁵³ and 0<T≤2³⁰, the absolute values of both 4(m−T)−Σf and Σg are below 2⁵⁸. The identity basis uses scale two and fits the same bound. The unrounded axis charges are ordinary integers. A public label of magnitude at most 2⁵⁸ and a slack in [0,2⁵⁹) leave the full difference below 2⁶⁰. [F2340–F2341](../Akita/SortedAxes.lean) and [F2320](../Akita/AxisBounds.lean) justify a deterministic lift. Verify the original input and attainment requirements before using the score limit. Use the bounds of the actual dictionary for other knot choices.

## Nested rectangles

For scale C give every participating query a public lower label Aᵢ≤C(mᵢ−T)−Σf and every participating key an upper label Bⱼ≥Σg. Omit every causal pair with Bⱼ≤Aᵢ by [F2342](../Akita/SortedAxes.lean). Rounding the two labels outward to a small grid preserves soundness. This uses a single pair of axis certificates, even though the omitted region may be a union of many overlapping rectangles. Treat disclosure, key membership, charging all eligible rows and columns, and a new reduction on the complement as costs. A verifier can compute a weighted omission count in a causal scan by maintaining the sums of past key coefficients up to each label. Individual omission decisions need no public bitmap.

The construction applies to any provably constant tail after removing a known baseline. For attention the threshold is measured in the original score units. Verify that no rounding before the score comparison invalidates the transformation.
