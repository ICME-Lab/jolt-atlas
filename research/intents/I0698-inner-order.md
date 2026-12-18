---
id: I0698
from: [I0001, I0521, I0672, I0684, I0687, I0696, I0697, F4755, F4760, F4768, F4795, F4893, F4894, F4903, F4959, F4966, O0369, E04853, E04941, E04942, E04943, E04944]
keywords: [sharp approximation order, signed rounding, integer direction, coercivity, quadratic score, half tie, outer comparison, normalization]
---

# Does the output constrain its own rounding test?

A [joint direction and residual](I0697-coupled-direction.md) initially admits large directions. The lifted energy bounds their magnitude. Once the original source is also recovered, can the [true ratio](I0684-ratio-direction.md) itself exclude the two outward comparisons? Look for the least order M at which M|bN−aD|<D suffices first for the radius and then for every signed comparison. Count arbitrary finite dimensions and positive scales. Use the attained cases to decide whether reducing M again would require a different hypothesis.

## Two distinct sharp orders

Use arbitrary finite integer rows X,h, radius R≥1, S=Σhᵢ², N=2ΣXᵢhᵢ>0, D=R²+S, and any a,b>0. Let E=bN−aD and Yᵢ=bXᵢ−ahᵢ. Use the [signed short edges](I0696-short-representative.md), including the sign of E at ties. The least common integer coefficients in the strict guard M|E|<D are

| Goal | M |
|---|---:|
| Force every accepted direction into [−R,R] | R+1 |
| Accept exactly the canonical directions | max(R+1,2R−1) |

These coefficients are uniform over the row and the choice of representative. A reader allowed to inspect more properties than this one guard may use a different sufficient test.

## First charge the other coordinates

Define Zᵢ=2bXᵢhᵢ−ahᵢ². The short edges give Zᵢ≥a(hᵢ²−|hᵢ|)≥0. At E>0 the tie toward zero makes the inner edge strict for every nonzero output. Thus

    Zᵢ ≥ a(hᵢ²−|hᵢ|) + |hᵢ| ≥ hᵢ².
    ΣZᵢ = aR²+E.

If one |hᵢ| exceeds R, then hᵢ²−|hᵢ|≥R²+R. The nonnegative contributions first give E≥aR>0. The improved inequality then gives E≥aR+R+1≥2R+1. Subtract hⱼ² from each Zⱼ and retain the excess at the offending coordinate. This gives S+(a−1)(R²+R)≤aR²+E and therefore S≤R²+E. The order R+1 would require R E<2R², a contradiction. At order R take the scalar X=h=R+1 and a=b=1. It passes with E=2R+1. See [F4967–F4972](../Akita/InnerScore.lean).

## Only the inward comparison is needed at the radius

At hᵢ=±R the one-coordinate bound gives 2R|bXᵢ|≤2aR²+E. If E≤0 then D≥2R² gives E(D−2R²)≤0, hence |D Xᵢ|≤RN. For E>0 the short outward inequality already transfers strictly to the full one.

Conversely, an honest direction has |D Xᵢ|≤RN by the axis competitor. With (2R−1)|E|<D this implies 2|bXᵢ|<2Ra+2. Integrality gives 2|bXᵢ|≤(2R+1)a, with equality possible only for E>0, the permitted case. All remaining thresholds have magnitude at most 2R−1. [F4973–F4977](../Akita/InnerEnds.lean) and [F4978–F4981](../Akita/InnerOrder.lean) prove both implications. The argument uses the actual sums. Any modular presentation must recover them first.

## The strict inequality is necessary even in the large band

For R≥2 take odd a=2k+1, b=1 and a tail t of squared norm R−2. Set

    h = (R−1, 1, t)
    h′ = (R, 1, t)
    X = a h + (k, k, 0)
    q = 2R−1, p = aq−1.

The two pairs (N,D) are R(p,q) and (R+1)(p,q), respectively. Every short residual for h is strict. Its error is −R and (2R−1)|E|=D. The first full value is R−1/2, so ties upward excludes h. [F4982–F4985](../Akita/InnerTie.lean) use [Lagrange's four-square theorem](https://leanprover-community.github.io/mathlib4_docs/Mathlib/NumberTheory/SumFourSquares.html#Nat.sum_four_squares) to realize this failure in six coordinates for every such R.

At R≥3 the canonical answer is h′. The same representative gives error −R−1 there. The weaker order 2R−2 passes on both rows and the short rule accepts h while rejecting h′. [F4986–F4989](../Akita/InnerSharp.lean) instantiate R=8192, a=760000001, t=(90,9,3,0,…) at width 1024. Both ratios are 760000001−1/16383 and the original independent source cap holds. The example concerns the arithmetic test with that representative. Neither output quality nor authenticated protocol performance is being compared.
