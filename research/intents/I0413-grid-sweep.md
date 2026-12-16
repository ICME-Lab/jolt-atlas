---
id: I0413
from: [I0160, I0406, I0412, F2739, F2742, F2743, E00387, E00399, E02849, E02851, E02853, E02854]
keywords: [integer box, monotone sweep, branch and bound, phase quantization, rank one, RMSNorm, rotary embeddings]
---

# Can we fit a shared phase table without enumerating pairs of codebooks?

Consider one frequency. Let G be the original gains in exact units 2⁻²⁴, H the public phase list at Q20, p the joint precision and D = 2^(44−p). Minimize

    ‖GHᵀ − D abᵀ‖²_F

over integer magnitudes at most 32767 and 127. The two vectors are independent. We can align both signs entry by entry (F2744). Use magnitudes below. [F2742](../Akita/ProductGrid.lean) reduces this search to visiting nearest feasible phase vectors along a scalar ray and finding their best gains. The unpenalized optimum at the origin is covered by the initial score zero.

## One sorted list

As t grows from zero, the rounded clipped phase bⱼ increases from k to k+1 at (2k+1)/(2Hⱼ) if Hⱼ is positive. Use the higher magnitude throughout a tie. F2745 checks nearest rounding including the endpoints. Visiting both sides of every grouped crossing therefore includes a minimizer, even if there are other minimizers with different tie choices.

Write R = ‖b‖² and U = ⟨H,b⟩. For R positive round Gᵢ U/(D R) to get the best gain. Each phase increment adds e = 2k+1 to R and h = Hⱼ to U. R/U is the mean of all included e/h weighted by h. The next e/h cannot be smaller. This proves monotonicity of U/R by cross multiplication. F2746 checks the step including preservation for the next marginal term. Even if R includes a fixed ridge term, once the inequality starts holding it continues to hold.

Every gain can now only decrease. Keep the greatest (2aᵢ−1)/Gᵢ among positive gains at the top of a heap. Lower that gain if the ratio exceeds 2U/(D R). Ties keep the larger magnitude. For M phase coordinates bounded by B and N gains bounded by A, sorting takes O(MB log(MB)) comparisons and maintaining the companion takes O(NA log(N+1)) heap work in the zero-penalty case. The same order handles all joint precisions. This count excludes copying a new incumbent. Its gains can also be recovered from the winning prefix's R and U.

## A safe early exit for a fixed prefix

Strip the constant target energy and divide the difference by D. Write C = D R ‖a‖² − 2 U ⟨G,a⟩. For any T with TR ≥ U²,

    0 ≤ ∑ᵢ (D R aᵢ − U Gᵢ)² = D R C + U² ‖G‖².
    T ‖G‖² ≤ −D C_best   implies   C_best ≤ C.

F2747 and F2748 check the two steps. Use the integer ceiling T = ⌈U²/R⌉, rounding in the conservative direction. For N ≤ 112, M ≤ 8192, |Gᵢ| ≤ 100·2²⁴, |Hⱼ| ≤ 2²⁰ and p in {6,10,14}, we have ‖G‖² < 2⁶⁹ and T ≤ ‖H‖² ≤ 2⁵³ by Cauchy–Schwarz. Also −D C_best ≤ ‖G‖² ‖H‖². The two sides fit signed 128-bit arithmetic. R < 2²⁷, U < 2⁴⁰, ‖a‖² < 2³⁷ and ⟨G,a⟩ < 2⁵³. The score terms fit as well.

## Returning to a rotation

For Q10 projected inputs x of width 128 use d = ⌊√(32∑xᵢ² + ε)⌋ positive, and round r = 2³⁰/d to the nearest integer. Then d ≥ 5|xᵢ| and 2dr ≤ 2·2³⁰+d. Under |xᵢ| ≤ 2²³, F2749 gives |r xᵢ| < 2²⁸. A pair of signed coefficients A and B for an output comes from the two products of gains and public phases, with the signs required by the rotation. The numerator r(A x_low + B x_high) has magnitude bounded by 2²⁸(|A|+|B|). The joint shift is 14+p. Remove at most that many common powers of two from A, B and the denominator before charging digits to the rounding remainder. Two zero coefficients need no remainder. One must still enforce the input bound and the range of the resulting output.

[Lean statements](../Akita/GridSweep.lean) and [axioms](../../bench/akita-opening-chain/results/grid-sweep/axioms.log) cover these lemmas. The C++ implementation, its application to particular checkpoint bytes and the quality of the rounded rotation are separate checks.
