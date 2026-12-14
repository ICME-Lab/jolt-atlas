---
id: I0184
from: [I0001, I0109, I0125, I0144, I0145, I0148, I0150, I0160, I0163, I0183, F0325, F0328, F0332, F0333, F0334, F0646, F0707, F0825, O0001, O0012]
keywords: [Qwen3-0.6B, Q10, RoPE, RMSNorm, Q4 rotation, spectral norm, score gap, integer certificate, completeness]
---

# Which layers provably fit the 32-bit gap witness for all signed inputs?

[O0001](../observations/O0001-attention.md) gives sample maxima. [O0012](../observations/O0012-qa-range.md) and the [earlier measurements](../../decision-log/LOG.md#L1343) rule out imposing [FlashProve's clamp](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L304-L313) while preserving all the intermediate values. Use the actual model gains, signed 24-bit raw projections and registered Q4 tables. Work one level above the set of reachable token sequences. A counterexample at this level rules out an argument using only these local hypotheses.

## Relative rotations

[RoFormer](https://arxiv.org/abs/2104.09864) factors the score using the two rotations. [Query-Key Normalization](https://arxiv.org/abs/2010.04245) uses a different normalization. Here the gain matrices are diagonal and neither a Q4 rotation nor the rounded scale can be replaced by its real-valued counterpart. In each two-channel block, use the operator norm of

    diag(gq) R_iᵀ R_j diag(gk)

where R contains the signed integers before division by 16. Check an integer upper bound λ for every relevant two-by-two matrix by testing the principal minors of λ²I − MᵀM. Use both same-channel and cross-channel products. The 64 pairs can have very different bounds.

## Small scales and bounded components

Let S be the input energy, h = floor(sqrt(32S+4295)) and s = floor((2³¹+h)/(2h)). Before gains and rounding the vector is x s / 2²⁴. Bound its squared norm using the two rounding intervals. When s is small the uniform estimate obtained by maximizing λ is particularly loose. Also bound the contribution from each pair by s²/2 using the signed width of x. For any threshold u ≥ 0, bound the sum of the weighted energies by u times the total bound plus s²/2 times the sum of the positive excesses of λ over u. Minimize over a finite set of thresholds.

Account for each rounding in the final score bound. Check the result with integer arithmetic on the public file. Where a 32-bit upper bound fails, search for a pair of legal keys and a query demonstrating that failure with exact normalization, positions and integer scores. Distinguish failure of a certificate from failure of the representation. Do not infer reachability of any raw projection from a sequence of tokens.

## Certificate arithmetic

The [Lean statements](../Akita/ScoreBounds.lean) run from F1103 to F1119. The exact sum of squares S is at most 2⁵³ by F0841. F0847 and F0848 supply the integer root and scale conditions. For 2 ≤ s ≤ 16 use H = min(2²⁹, floor(2³¹/(2s−1))) and

    E(s) = s² min(2⁵³, floor(((H+1)²−4295)/32)).

For s ≥ 17 use E = 136 · 2⁴⁸ by F1104. For a pair the cap on each squared scaled coordinate sum is 2⁴⁷s², or 2⁴⁶s² for one coordinate. The tail uses the largest weight as threshold, so it requires no tail cap. In the small-scale classes, F1106 applies to the sum of either the 64 weighted pair energies or the 128 weighted coordinate energies. Use a single threshold per side and per scale. Take the maximum over scale classes on each side independently.

For the coordinate refinement, check positive weights u,v on the query, k,l on the key and the positive semidefiniteness of diag(k,l) − Mᵀ diag(u,v)⁻¹ M. [F1108](../Akita/ScoreBounds.lean) gives 2|xᵀMy| ≤ ux₁² + vx₂² + ky₁² + ly₂². The test multiplies by uv and requires no inversion. Equal weights give the pair certificate. F1118 includes the signs of the cross terms.

The ideal rotated vectors have common denominator A = 2²⁸. Sum the two weighted budgets for an upper bound on twice the absolute ideal score numerator. Use this same budget twice for the directed difference, cancelling the factor of two. Divide by A² and round up. The total scaled input energy is at most 200 · 2⁴⁸ in every case. The integer phases satisfy c²+s² ≤ 289. Hence each ideal vector has norm at most 16 times its maximum absolute gain. The error in each component is at most 3/2 units after both roundings, or at most 17 in norm across 128 components. F1115 and F1116 therefore add 34(16(max|gq|+max|gk|)+17) to the gap budget.

[O0043](../observations/O0043-score-bounds.md) gives the model-specific result. [The generator](../../bench/akita-opening-chain/research/causal/score_bounds.py) uses the absolute rotation coefficients and proposes the weights. [A separate checker](../../bench/akita-opening-chain/research/causal/check_scores.py) enumerates both signed phases directly, checks both minor tests, and replays the example on full 128-channel rows. The arithmetic certificate applies to the listed public files. It does not prove that the files were generated from any other model.
