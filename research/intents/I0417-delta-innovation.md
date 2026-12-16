---
id: I0417
from: [I0001, I0392, I0396, I0397, I0398, I0399, I0400, I0401, I0406, I0415, I0416, F2674, F2680, F2687, F2696, F2762, F2782, O0132, O0140, E02881, E02883, E02884, E02886, E02888]
keywords: [Gated DeltaNet, quantization, innovation, write gate, weak gate, rank one update, exposure, causal lift, Akita]
---

# Can the gate preserve fine writes at the cost of one projected multiplication?

A small gate can erase a persistent signal when the whole write is rounded. Carrying the lost fraction depends on how keys change. Instead round the predicted value residual (the innovation) once and apply the integer gate to that code exactly. Reuse the integer [clock](I0399-delta-clock.md), the [causal lift](I0400-delta-lift.md) and the two [projected reads](I0398-delta-band.md). This candidate for the shared recurrent layers of [the two hybrid models](I0392-qwen-targets.md) still needs quality and cost comparisons.

## Arithmetic

Fix an integer g≥1 for a stream, L=128, J=256, β=b/J in [0,1], W=12, 32≤s≤64, p=2ⁿs. Keep n and p nondecreasing. The integer key and query vectors K and Q have norms at most L. Each V channel is integral with |V|≤4096. Take the query scale into account in Q or downstream. Let ℓₜ be the first live write with nᵢ+W≥nₜ, including t. Put

    Dₜ = 2^W sₜ,     Cₜ = L² Dₜ,
    Nₜ⁻ = Σ_{ℓₜ≤i<t} 2^(W+nᵢ−nₜ) sᵢ Kᵢ (bᵢ Uᵢ)ᵀ,
    Uₜ = RN(g Vₜ − Kₜᵀ Nₜ⁻/(J Cₜ)),
    Nₜ⁺ = Nₜ⁻ + Dₜ Kₜ (bₜ Uₜ)ᵀ,
    Yₜ = RN(Qₜᵀ Nₜ⁺/(J Cₜ)).

RN rounds to nearest with ties upward, including negative ties. The sign of the prediction is inside the round when translating by the integer gV (F2788). Matrix units are N/(JgLD) and output units are Y/g. The physical rounding error in the scalar drive is at most β/(2g). Zero gate means zero write even for nonzero U.

## What changes for Akita

The full matrix stays implicit in the relation. F2789 moves each bᵢ onto the random projection of Uᵢ onto the value axis before multiplying by the projected history. Thus b can multiply one field element per head and position. It still needs binding and a product relation. The gate also occurred in the old update verification. Private cutoffs, clock coefficients and consistency of the source openings remain necessary.

The two rounded divisions now use the same divisor JC=2³⁴s≤2⁴⁰. In the [two-word layout](I0415-clock-carry.md), split each centered error into 2³⁰h+2¹⁵a+r. Check −8s≤h<8s, 0≤a,r<32768 with r virtual. This uses 25344 typed pairs and 32768 unsigned digits, 58112 records in all before padding. The previous 60160 also included an 11-bit digit table for Y. Both require four early 16-bit words and six scalar lookups per pair of divisions, in addition to quotient checks. The wider Y residual and the Jg-fold increase in the implicit state scale can cost storage and arithmetic. Check caches, downstream normalization at the new output scale, digit distributions, other uses of the 11-bit table and end-to-end openings before inferring any net gain.

## Sufficient precision and length conditions

[Lean](../Akita/DeltaInnovation.lean) and [axiom checks](../../bench/akita-opening-chain/results/delta-innovation/axioms.log) cover these steps for one value channel. Let k=K/L, q=Q/L and αₜ=pₜ₋₁/pₜ. Start the full prefix X at zero in refined units and set Xₜ₊₁=αₜXₜ+kₜβₜUₜ. The omitted part at a read is cX_{ℓₜ} with |c|≤1/4096. Define S₀=0 and Sₜ₊₁=αₜ² Sₜ+βₜ. Suppose g²(1+αₜ² Sₜ)≤2²⁰ at each step.

- F2783–F2787 propagate ‖Xₜ‖²≤(4100g+1400)² Sₜ. In particular the full norm is at most 5632000, so the omitted term is at most 1375. With m the full predicted value and r its omitted part, the rounded update is within 1/2 of gV−m+r. The energy charge for a drive β(U+m) is at most β(4100g+1400)².
- For g≤128 the separate value, prediction and omission bounds suffice. For larger g use 4100g+1400≤4200g and (4096g+|m|)²≤2·4200²·2²⁰. This keeps the target below 6400000 in magnitude. The proof applies the signed modular lift at prime 2⁶⁴−59 with the independently checked quotient caps of 2²³ and centered remainders, using only previously lifted steps. Unbounded integer powers in the history need no individual lift.
- F2791 gives the public sufficient test Tg²≤2²⁰. Examples are g=16 for T=4096, g=2 for T=262144 and g=1 for T=1048576. Alternatively let P be the sum of gates within the current exponent class. If P≤r, F2792 bounds (s/32)²(S−P)≤4r/3, whence 3S≤7r. At a jump the multiplier on the old squared mass is at most one quarter in the scaled coordinates. F2793 allows g²(3+7r)≤3·2²⁰, for example g=16 and r=1755 independently of T. A private gate cap needs a certificate such as a running integer sum with checked resets. No gate distribution is assumed here.
- F2790 bounds state deviation due to rounding alone by √S/(2g) in original units on the unexpired recurrence with the same clock and inputs. For expiration first use [the omitted-prefix argument](I0401-delta-forgetting.md) with the same realized additive errors on the unexpired trajectory. Include projection and a final 1/(2g) read error. This comparison does not cover changes to normalization, input projections, gate generation, clipping, clock choice or later layer inputs.

The key empirical issue is the distribution of errors in the resulting integer inference and the available precision at the actual state and gate scales. No assumption about an FP8 checkpoint enters this construction.
