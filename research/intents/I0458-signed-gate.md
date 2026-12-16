---
id: I0458
from: [I0001, I0059, I0109, I0265, I0432, I0443, I0444, I0456, I0457, F0058, F0333, F3019, F3026, F3027, F3028, F3119, F3121, F3124, F3126, F3129, F3130, O0177, E03237, E03238, E03239, E03240, E03241, E03242, E03243, E03244, E03245]
keywords: [asymmetric lift, integer SiLU, signed quadratic, Frobenius norm, matrix certificate, public bias, gate saturation, signed quotient]
---

# Can one exceptional channel use the whole field without another witness?

The [common-input Gram estimate](../observations/O0177-ffn-gram.md) leaves one last-layer output above 2⁶² on the v16 Qwen3 panel with the positive activation cap removed. The old restriction cannot be justified for every input of this FFN in isolation. Keep the same output denominator, activations and field. Seek a sharper bound for each sign separately. [F0333](../Akita/ScoreBridge.lean) already used the difference between true and reconstructed integers to handle a large Q10 product.

## A signed gate sum

Use [I0457](I0457-ffn-gram.md)'s notation. Let D now include the desired output sign. Compute Y=Σⱼ Dⱼ Uⱼ f(Gⱼ). For a=⌊(G+32)/64⌋, require min(0,a)≤f(G)≤max(0,a). Both the registered table and identity extension have this property. F3132 gives |128 f(G)−G|≤|G|+64. The correction can have either sign.

At registration choose k>0 and two nonnegative integers aⱼ,bⱼ per unit with aⱼ bⱼ≥k². By F3133–F3134,

    256 k Y ≤ xᵀ A x + 128 k Σⱼ |Dⱼ Uⱼ|,

where

    A = Σⱼ [ |Dⱼ| (aⱼ uⱼ uⱼᵀ + bⱼ gⱼ gⱼᵀ) + k Dⱼ (uⱼ gⱼᵀ + gⱼ uⱼᵀ) ].

The cross terms retain the signs of the actual Down matrix. Reversing D can change the bound even though all individual magnitude bounds are unchanged. For v16 set xᵢ=Hᵢ/cᵢ. Work on 8x with radius 8L and the effective u,g. F3141 cancels the factor 64 on the quadratic before taking the floor. F3142 applies the label bound at G, the true integer projection, even when Hᵢ is not divisible by cᵢ. The quadratic is a dot product against x⊗x, whose Euclidean norm is at most L². For U₁ bounding Σ |Dⱼ Uⱼ|, F3135–F3137 yield

    Y ≤ floor((floor √(L⁴ Σᵢₗ Aᵢₗ²) + 128 k U₁)/(256 k)).

The two matrices must be independently checked at registration. They are unnecessary as inference witnesses. This signed bound applies to the final sum. Use the [absolute product bound](I0457-ffn-gram.md) or wider arithmetic for intermediate sums.

## Choosing the coefficients

Relax a/k to λ and b/k to 1/λ. In the squared Frobenius norm of the resulting A, the derivative with respect to log λⱼ contains a positive multiple of

    λⱼ uⱼᵀ A uⱼ − (gⱼᵀ A gⱼ)/λⱼ

for a nonzero weight. Start with λⱼ=‖gⱼ‖/‖uⱼ‖. Replace each ratio by the geometric mean of itself and the suggested stationary value √((gⱼᵀ A gⱼ)/(uⱼᵀ A uⱼ)). This is a heuristic. Test only valid integer coefficients in the final certificate. The exact recomputation makes the proof independent of convergence and numerical fitting.

## Lifting unequal intervals

If X∈[a,b] and a candidate reconstruction Z∈[c,d] with equal residues modulo p, it suffices that b−c<p and d−a<p (F3138). The admissible Z values may span a full 64-bit word as long as the true interval stays far enough inside it. In particular the 59 residues with two representatives among 2⁶⁴ consecutive integers must be excluded from the true interval.

At p=2⁶⁴−59, let y store the signed 32-bit value round(X/2³²)+2²⁸. Check two unsigned 16-bit words l,h and

    X ≡ 2³²(y−2²⁸)+l+65536 h−2³¹  (mod p).

For X between −10157667644275083161 and 6228066523695970725, F3139 forces the precise quotient and remainder and F3140 admits every true rounded word. Subtract the bias before using the result in the residual. A linear projection absorbs the constant with the sum of its active coefficients. The shifted quotient has to be range-checked or publicly validated. The unshifted quotient need not fit int32. A downstream accumulator, final normalization and any residual range must still be checked.

[Lean proofs](../Akita/SignedGate.lean) and [axiom report](../../bench/akita-opening-chain/results/signed-gate/axioms.log) cover the algebraic conditions. The numerical endpoints are an instance of the lift. Their derivation from the checkpoint is a separate computation.

## Assessment

[O0178](../observations/O0178-signed-gate.md) establishes a real local obstruction and verifies the signed certificate. Use the simpler absolute Gram check on ordinary rows. For exceptional rows this once-per-model calculation is preferable to a per-occurrence range witness if it passes. Measure the identity tail separately from the original control, carrying the wider unshifted value into the final residual.

[On frozen inputs](../observations/O0181-channel-gram.md), layer 2 is responsible for a large change on the first position even though the total clipped fraction is tiny. Separate a first-position override and the layer-27-only intervention before drawing conclusions about the role of the identity tail.

With a changed [fine prefix](../observations/O0235-folded-prefix.md), a symmetric absolute product bound suffices for the field identity even at the previously difficult last channel. The original one-sided argument remains useful where a numerical quotient still has to fit a tighter range.
