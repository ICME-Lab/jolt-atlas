---
id: I0528
from: [I0001, I0110, I0442, I0468, I0469, I0471, I0472, I0473, I0475, I0476, I0480, I0493, I0496, I0511, I0512, I0514, I0523, I0527, F3013, F3015, F3016, F3222, F3223, F3239, F3240, F3245, F3258, F3368, F3463, F3524, O0188, O0190, O0208, E03703, E03704, E03708, E03709, E03711, E03712]
keywords: [Akita, coupled rounding, oblique lattice, prime power, adjugate, cyclic quotient, rotary embedding, weak opening, integer lift, shared residual]
---

# Can two 24-bit divisions use three equal digits and retain weak quotient recovery?

In [coupled rounding](I0442-coupled-rounding.md) the dyadic rule reduces the number of sources, but [ramification](I0469-dyadic-lift.md) interferes with using a short product to remove the quotient check. The [exact pairs](I0527-weak-pairs.md) keep independent nearest decisions at the expense of two short planes and a joint lookup. Change the rounding basis at registration when the accuracy trade is acceptable. Preserve deterministic verification of the resulting arithmetic.

## A fixed determinant

Take q=65437 and the integer matrix T with rows (256,−11) and (−9,256), so det T=q. With two signed integer numerators m,n impose

    (m,n)ᵀ = (x,0)ᵀ + T · ((y,z)ᵀ + q(u,v)ᵀ).

Require x,y,z in [−32718,32718]. For each pair commit x and both outputs. Derive y,z as affine virtual inputs to the same 65437-entry dictionary. Impose both equations over the field. No orientation, exceptional type, reciprocal of a secret scalar or weighted return on x is needed. Each input has exactly one integer representation as follows.

1. With D(a)=floor((a+32718)/q), C(a)=a−qD(a), let h=m+14570n, d=D(h), x=C(h). The row (1,14570) times T equals q(−2,57).
2. Take a=256d−57n, b=9d−2n. Output u=D(a), v=D(b) and use y=C(a), z=C(b).

Relative to T⁻¹(m,n)ᵀ/q the two absolute errors are bounded by 2149343574/q² and 2141262228/q². They are below 0.50195 and 0.50007 output units respectively. Rounding the numerator coefficients and choosing a different normalization or quantizer incur separate errors. Directly taking (m,n)ᵀ=T w with integer w forces x=0. Use the extra precision before the adjugate.

## Recover each output on its actual carrier

The adjugate gives two scalar field equations with right sides q²u and q²v. The left sides are

    A = 256(m−x) + 11n − qy
    B =   9(m−x) + 256n − qz.

Each fits 2⁵⁶ in magnitude for |m|,|n|≤2⁴⁷. Use the [complete word certificate](I0473-weak-checkpoint.md) for u. Its multiplier has mass at most 102 and the corresponding Z is bounded by 1108343775. For qu take the same multiplier and qZ. Since 102·2⁵⁶+q²·1108343775<P, [F3240](../Akita/PackedDivision.lean) first forces q to divide A. Use F3240 again on A/q, bounded by 2⁴¹, with the original Z. Recover the integer output and field equality. Repeat independently for v. Substitution in both scalar equations now recovers the integer pair. This requires neither a shared multiplier between u and v nor a known small representative of either beforehand. The scalar divisor stays fixed on unrelated packed positions. Include every position with a valid equation or separate padding constraint, and justify the actual weak product and commitment of the selected output alphabet.

For weights p,r on the virtual lows the transpose satisfies

    q(py+rz)=(256p+9r)(m−x)+(11p+256r)n−q²(pu+rv).

This preserves time separability for a fixed channel pairing. Include the read of x at both range and arithmetic endpoints. [F3550–F3556](../Akita/ObliquePair.lean) and [the axiom audit](../../bench/akita-opening-chain/results/oblique-pair/axioms.log) cover the two-dimensional arithmetic. The authenticated source of m,n, histogram equality, opening security and full proof cost remain separate.

## Longer blocks

The same idea suggests one extra digit for n=4,8,16 positions. Let b=2^(16/n) and take signed digits c with Σᵢ bⁱcᵢ=99. Use columns b eᵢ−eᵢ₊₁ and final column b eₙ₋₁−c. The integer map f(w)=Σᵢ bⁱwᵢ takes their images to 0 and q. Reduce x=C(f(w)), then solve Tt=w−e₀x in integers starting with tₙ₋₁=D(f(w)). Center t to obtain virtual digits and output. Multiplication by the adjugate again gives q² per output regardless of the block size. Check the bounds, terminal, numerical quality and cost against the original dyadic ladder. The longer-block construction is outside the two-dimensional formalization.

The [frozen comparison](../observations/O0239-oblique-pair.md) found few departures from independent nearest on the same integer input. Approximating the coefficients at the shorter scale was much more expensive in error. Explore per-head scaling before claiming this arithmetic usable.

[The follow-up](../observations/O0241-head-balance.md) brought the dense coefficient option close to the wider fixed control at h=8. The remaining issue is forming and proving the slopes. Revisit the coupled residue map whenever a common or affine coefficient construction avoids the dense table.
