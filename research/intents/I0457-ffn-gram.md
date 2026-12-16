---
id: I0457
from: [I0001, I0162, I0184, I0258, I0265, I0392, I0412, I0432, I0443, I0444, I0456, F0811, F0813, F1114, F2739, F2968, F3019, F3020, F3021, F3026, F3027, F3028, O0169, O0170, E03223, E03224, E03225, E03226, E03235, E03236]
keywords: [SwiGLU, integer envelope, weight Gram matrix, rank one tensor, bilinear form, saturation, signed lift, mixture coefficients]
---

# How much integer headroom does the common FFN input buy?

The [virtual FFN](I0443-virtual-swiglu.md) removes the committed activation. Its values need no longer fit a single signed word. The [v16 quality screen](../observations/O0170-swiglu-quality.md) still encountered clipping. Can we remove this constraint or spend the slack on a [mixture of experts](I0456-routed-ffn.md) without adding a range test per hidden unit?

## Model-only bounds

For one output let D be the signed Down weights, d=|D|, and uⱼ,gⱼ the effective Up and Gate vectors after applying the input diagonals. Write Uⱼ=x·uⱼ, Gⱼ=x·gⱼ. In v16, xᵢ=Hᵢ/cᵢ with norm at most L=2064. Clear all denominators by C=8 in the integer lemmas. The dot products then scale by C and the radius becomes CL. Cancel the matching powers before taking integer floors. Both unscaled dot products are integers since the effective weights include cᵢ. See F3019 and F3028 for the normalization and diagonal checks.

Write Kᵤ and K_g for the two Gram matrices and Tⱼₖ=uⱼ·gₖ. All absolute values and products inside the following matrices act entrywise. Define Q(W)=dᵀ W d. Round upward when compressing the nonnegative entries. Each square root in an upper bound on an integer can then be rounded down.

For the capped case, choose the signs of d so their signed sum of Up vectors has dot product Σ dⱼ|Uⱼ| with x. Its squared norm is at most Q(|Kᵤ|). F3120–F3121 give

    Σ dⱼ |Uⱼ| ≤ U₁ = floor √(L² Q(|Kᵤ|)).

One may take the minimum with the old sum of individual ceilings and the weighted Cauchy bound below. F3125 multiplies this bound by the activation cap. The absolute sum construction also covers partial sums in any order.

## Labels with an identity tail

On the raw Q16 address, let a=⌊(G+32)/64⌋. Require |f(G)|≤|a|. This holds for the registered Q10 table and its linear positive and zero negative tails. Hence 64|f(G)|≤|G|+32. For P bounding Σ dⱼ |UⱼGⱼ|, F3124 and F3126 give

    |Σ Dⱼ Uⱼ f(Gⱼ)| ≤ floor((P+32 U₁)/64).

Three independent ways to choose P follow from the same construction.

1. Use x⊗x against uⱼ⊗uⱼ. The weighted energy Σ dⱼ Uⱼ² is at most U₂=floor √(L⁴ Q(Kᵤ∘Kᵤ)). Compute G₂ similarly. Use P=floor √(U₂ G₂). The same Cauchy argument with a constant second vector gives the alternative U₁=floor √(U₂ Σdⱼ). See F3119, F3122–F3123 and F3131.
2. Use uⱼ⊗gⱼ instead. Its inner product with x⊗x is UⱼGⱼ. F3128 gives P=floor √(L⁴ Q(|Kᵤ∘K_g|)).
3. Use uⱼ⊗gⱼ+gⱼ⊗uⱼ. The inner product doubles. The Gram entry is twice the sum of two products. F3129–F3130 give P=floor √(L⁴ Q(|Kᵤ∘K_g+T∘Tᵀ|)/2). Take the absolute value after the addition. This can preserve cancellation.

All three bounds apply to the absolute sum of contributions as well. Their derivation does not allocate a tensor witness, change the lookup address or move a rounding boundary. Computing and certifying them at registration has a cost. Use the old bound wherever it already suffices.

## Scale and lifting

If nonnegative integer route weights sum to M, F3127 bounds the mixture by M times the largest expert bound plus the shared branch. This assumes no intervening rounding and aligned denominators. It does not license multiplying a dense-model result by the number of experts without checking their actual matrices.

A uniform 2⁶² numerator bound at divisor 2³² suffices for both completeness and exact lifting with |y|≤2³⁰. If an upper bound B is larger, B+2⁶²+2³¹ < 2⁶⁴−59 still rules out a nonzero multiple of the prime for an admitted y and a 32-bit remainder. A restricted output check may then reject valid rows. Accumulation precision is a separate question. Removing the cap changes inference and requires its own quality comparison.

[Lean](../Akita/FFNGram.lean) and [axiom report](../../bench/akita-opening-chain/results/ffn-gram/axioms.log) cover the finite algebra and inequalities. The model computation and the registration process are separate obligations.

## Assessment

[All v16 channels](../observations/O0177-ffn-gram.md) support a higher common cap. Removing the cap entirely leaves only the last layer’s output 35 above the sufficient threshold. Try a signed bound, an explicit input witness and a local alternative for this row. Recompute the same inequalities on each new matrix family. The worst-case slack is not a property of the architecture alone.

The [signed test](../observations/O0178-signed-gate.md) found an input outside the old quotient interval. A one-sided quadratic on each sign and a biased lift close the remaining case independently of how often it occurs.

The [exact prefix](../observations/O0235-folded-prefix.md) permits an absolute mixed bound greater than a signed machine word by bounding the reconstructed endpoints first. This removes the exceptional field case for ten new registrations.
