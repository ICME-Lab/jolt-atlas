---
id: I0425
from: [I0001, I0184, I0242, I0327, I0392, I0406, I0412, I0413, I0414, I0418, I0419, F1104, F1105, F1110, F1114, F1116, F1118, F1119, F2309, F2749, F2753, F2811, O0043, O0132, O0143, O0146, O0149, O0150, E02846, E02895, E02943, E02944, E02948, E02950, E02954, E02956, E02957]
keywords: [QK normalization, reciprocal scale, partial rotation, spectral bound, signed code, direct gap, Qwen, Akita]
---

# Can the gain grid determine the attention proof alphabet before inference?

For each rotary pair scale the query gains by λ and the key gains by 1/λ. For untouched coordinates use one factor per coordinate. The query and key positions can differ. Even a common gain factor γ on both roles simply changes the continuous score by γ² (F2874). Compensate with a new exponential table. Apply factors to the post-normalization gains at registration. The integer implementation still rounds each coefficient and each result. This is a candidate model change, requiring the [quality comparison](I0406-bf16-quality.md).

[QServe](https://arxiv.org/html/2405.04532v2#S4.SS2) ties scales within a rotary pair. [HiFA4](https://arxiv.org/html/2607.04302v1) studies calibration after rotation. Here both outputs are quantized. With positive coordinate caps A and B, λ²=B/A minimizes max(Aλ,B/λ) by F2875. For query and key rounding radii a and b, the two linear terms in the dot error bound cost aB/λ + bAλ, minimized at λ²=aB/(bA) by F2876. There is also the cross term ab. Using the RMS gain pair norm for A,B is a proxy for the activation sizes. With final shifts u and v, a/b=2^(u−v). Before quantizing the gains and divisors the choice of λ cancels the difference between u and v at fixed u+v. Clamp or bypass zero and out-of-range gains explicitly.

## Direct arithmetic

For a signed Q10 input vector x of width d in {128,256} take S=Σx², m=4096/d, h=⌊√(mS+4295)⌋. Let G bound the absolute Q8 gain codes after any rescaling. A public Q8 rotation uses (c,s) with c²+s²≤257² (F2877). Use (256,0) on arbitrarily paired unrotated coordinates. Require a common positive divisor D≥h·2ᵘ for each head. Direct division uses equality. The [shaped rule](I0419-root-grid.md) also qualifies when its range conditions and exact fallback are checked. Round the signed numerators divided by D to nearest, upward on ties. The resulting codes have units of 2^(u−10) before undoing gain rescaling.

For one pair the pre-division squared norm is (c²+s²)(g₀²x₀²+g₁²x₁²). Summing over pairs bounds it by (257G)²S. F2880 gives 4294mS≤4295h². Thus a nonnegative R satisfying

    4295 (257 G)² ≤ 4294 m (2ᵘ R)²

bounds the entire unrounded vector norm. Each rounded coordinate has magnitude at most R+1/2. The rounded norm is at most R+e with e=6 or 8 according to width. Every visible integer score gap from a row maximum is in [0,65536) if

    2 (R_Q+e)(R_K+e) < 65536.

F2878–F2889 cover these steps. The maxima can use distinct gains and radii for Q and K. F2889 gives a particularly simple sufficient threshold for d=256, u=v=8 and G≤688 on both sides. For the common table with γ=1 the exponent in a real exponential is then −gap/256. For γ≠1 divide by γ² as well. The integer function fixes its own rounded labels and zero threshold. An authenticated single gap table is possible under the test. The mask, true maximum, field-to-integer rule, mass, values, openings and [direct gap argument](I0327-direct-gaps.md) still need to be enforced. At T>65536 positive labels use a different layout. The separate Qwen4 pooled selection scores have different normalization and are excluded.

## Reciprocal arithmetic and counterexamples

For Qwen3 with a Q14 reciprocal r, F2887 combines [the earlier tail energy](I0184-score-bounds.md) with the two-coordinate cap 2⁴⁷ under signed inputs of magnitude at most 2²³. Then (x₀²+x₁²)r²≤136·2⁴⁸. For a joint p-bit gain-phase product and squared norm bound C² on its two coefficients, use the pair radius √(136·2⁴⁸ C²)/2^(14+p) before the final rounding. This is a per-pair bound. Applying it as a global head bound without summing the energies would be invalid.

F2890–F2891 give local examples with fixed coefficient codes. F2892 shows why an outlier cannot always be removed by an exact integer refactorization. A tiny change in one product can make it possible. The mapping from a release to particular candidate integers is checked separately. See [Lean](../Akita/HeadBudget.lean) and [axiom inspection](../../bench/akita-opening-chain/results/head-budget/axioms.log).
