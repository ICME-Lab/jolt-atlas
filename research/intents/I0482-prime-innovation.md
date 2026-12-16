---
id: I0482
from: [I0001, I0392, I0398, I0399, I0400, I0417, I0423, I0424, I0431, I0446, I0467, I0468, I0472, I0473, I0475, I0480, F1749, F2684, F2789, F2866, F2868, F2870, F3244, F3258, O0160, O0184, O0185, O0188, O0194, E03424, E03425, E03426, E03427, E03428, E03429, E03430, E03431, E03432, E03433]
keywords: [Gated DeltaNet, virtual state, innovation, prime divisor, clock mantissa, signed source, quotient recovery, Akita, weak opening, causal inference]
---

# Can the same small prime remove a digit and a quotient test at both recurrent reads?

The [previous innovation](I0417-delta-innovation.md) multiplies each stored code by both the write gate and the mantissa. The [exact guarded pair](I0480-guarded-pair.md) saves half a range word per 40-bit remainder. There is also freedom in the interpretation of the stored code. Spend that freedom to eliminate the product with the mantissa and choose the divisor to make the [weak opening](I0472-packed-division.md) useful in causal order.

## Revised integer recurrence

Use L=128, W=9, A=L²2^W=2²³, integer gate 0≤b≤256, integer gain g≥1 and |V|≤4096. Let s run from 257 through 511 with n and 2ⁿs nondecreasing. Put M=A s and D=2147483893. For each t use the [same cutoff](I0399-delta-clock.md) nᵢ+W≥nₜ. For integer key K and query Q with norms at most L set

    N⁻ₜ = Σ_{live i<t} 2^(W+nᵢ−nₜ) Kᵢ (bᵢ Uᵢ)ᵀ
    Uₜ = RN((g Vₜ Mₜ − Kₜᵀ N⁻ₜ)/D)
    N⁺ₜ = N⁻ₜ + 2^W Kₜ (bₜ Uₜ)ᵀ
    Yₜ = RN((Qₜᵀ N⁺ₜ)/D).

RN uses half ties upward. The prime is denoted Q in [the Lean module](../Akita/PrimeInnovation.lean). Both ratios are computed with the same constant. The code U has deliberately variable units. The forward and reverse reductions see the separable factor in [F2684](../Akita/DeltaClock.lean). The projected write uses the gate alone. The mantissa still multiplies the current input in the U numerator.

Interpret the state as N/(L M) and both U and Y in units D/M, all scaled by g. For a write i, put kᵢ=Kᵢ/L, βᵢ=A bᵢ/D and U*ᵢ=D Uᵢ/Mᵢ. Its contribution at t is

    (2^nᵢ Mᵢ)/(2^nₜ Mₜ) · kᵢ βᵢ U*ᵢ.

F3295 proves the corresponding scalar read. Now 0≤β≤1 and its absolute difference from b/256 is at most 245/D. The half-unit error on either normalized read follows from D≤M by F3296. Interpret the external query as D Y/(gM), with this scale included in the following normalization and epsilon. The raw gain, mapping into V and gate and the normalized output consumer all affect task accuracy.

An alternative uses one prime per time as the clock itself and rounds b s/256 to an integer. Small gates can then disappear. A constant D keeps the original time coefficients and all nonzero b. A change of gate numerator or of the clock alphabet requires reconsidering the exposure, rounding and the [expiration inequality](I0467-band-energy.md). Here 511·513≤257·1023.

## Recover a signed output before using it

For the selected numerator m, use u to denote the desired stored code. Require

    r = m+1073741946−D u = 45155 h + l,     0≤h,l<47558.

F3290–F3291 give primality and exact coverage. Center h in a signed source and derive l as a field expression. Check their membership in one unweighted range. Write u=v+65536t with public |t|≤255 and a signed source for v. No range on v is used for soundness. Set Z=m+1073741946−r−D·65536t. If |m|≤6400000·2³² then |Z|≤2⁵⁶. F3292–F3294 recover the recombined integer by the [orbit rule](I0475-orbit-divisor.md) under

    ‖α‖₁≤102,    α≠0,    ‖αv‖∞≤1108343775 in a certified short representative,
    102·2⁵⁶ + D·1108343775 < 2⁶⁴−59.

Here D≡5 mod 8 and 305933918 is a square root of −1. The numerator bound used for this step must follow from previously recovered values and the checked current inputs. One orbit must not depend on a future write in the same orbit. Pack the U values of one row across channels, and only after that row is recovered, use its post-write numerators. Apply the same argument to each Y orbit. Other orbits may share the ambient word. Recheck any padding. No conclusion about the canonical split of u is required. All consumers must use v+65536t. Honest |u|≤12800000 gives |t|≤196. The [axiom check](../../bench/akita-opening-chain/results/prime-innovation/axioms.log) covers the local statements. The complete induction needs a bound on the real trajectory with the scaled U*.

## Cost and remaining tests

For a 128-channel pair of reads, relative to three remainder digits and one independently checked signed low per result, this would remove 512 range occurrences and 256 early upper digits. Relative to the guarded pair with that low test it removes 384 occurrences and 128 early digits. The new total per value head and position is 512 range occurrences and 512 signed inputs including the quotients. Both comparisons need their respective high representations, commitment catalogs, clock proof, model linkage, state reductions and downstream reads. They count no saved work in the model itself.

[The coordinate-key stress](../observations/O0196-prime-innovation.md) motivates testing the signed source width at more than one gain. Changing the clock unit can cost many high corrections, and error depends on gate and input structure. Independent-query behavior, real model quality and proof speed remain open.
