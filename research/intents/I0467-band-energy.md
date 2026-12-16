---
id: I0467
from: [I0266, I0392, I0397, I0398, I0399, I0401, I0417, I0422, I0423, I0424, I0430, I0431, I0464, F2673, F2674, F2687, F2695, F2789, F2866, F2942, O0113, O0132, O0160, O0184, E03309, E03311, E03312, E03313, E03314, E03315, E03316, E03317, E03318, E03319, E03320, E03321]
keywords: [Gated DeltaNet, expiration, energy balance, innovation, sparse correction, positive semidefinite kernel, mantissa gap, Akita]
---

# Can a short clock window certify a small population of large writes?

[Integer innovations](I0417-delta-innovation.md) permit the matrix to stay implicit. The [causal lift](I0424-window-envelope.md) still needs an independently bounded innovation in each value channel. In one implementation a full signed 24-bit range takes two ordinary words. The observed [Maverick tail](../observations/O0113-low-bit-operators.md) suggests a low word and a sparse high correction instead. Seek a deterministic limit on the exception population for the recurrent targets without assuming their values have a particular distribution.

## The boundary between exponents matters

Use a nondecreasing clock P=2ᵉs, H≤s≤M, retaining a write through exponent e+W inclusive. Normalize the state by the current P. At a fixed exponent e let aₑ be the sum of its actual new vector writes weighted by s/M, as evaluated at the end of the band. Use zero before the initial band and in all missing exponents. Then

    hₑ = Σ_{d=1..W} 2⁻ᵈ aₑ₋d,     xₑ = r hₑ,     yₑ = aₑ + hₑ,     r=M/H.

At the start of the band x is the earlier live contribution evaluated at mantissa H. At the end y includes the current writes at mantissa M. Include these two mathematical boundaries even if no observation has that exact mantissa. All intermediate decays within the band are contractions. Write τ=2⁻ᵂ⁻¹. The finite delay relation is

    xₑ₊₁ = (r/2) yₑ − rτ yₑ₋W + τ xₑ₋W.

Suppose r/2+rτ+τ≤1, equivalently M(2^W+1)≤H(2^(W+1)−1). The squared norm of the right side is at most the sum of the three squared norms weighted by the corresponding coefficient magnitudes. Sum over the first n bands. A delay with zero initial state can only lower the sum of squares. The left side starts at index one and includes an extra nonnegative term at n. Thus for every finite n

    (1−τ) Σ‖xₑ‖² ≤ (r/2+rτ) Σ‖yₑ‖² ≤ (1−τ) Σ‖yₑ‖².

In particular expiration has a nonpositive net contribution to the summed budget even if a deletion increases the norm in an individual step. [F3188–F3193](../Akita/BandEnergy.lean) prove the finite contraction and the aggregation of any compatible local cost. No distribution, distinct-key property, exact real exponential or large-horizon limit enters. This is a sufficient condition. A failed inequality alone does not exhibit a negative direction.

## Price of an innovation

For a pre-write column z, normalized key k, gate b and effective drive v use m=⟨k,z⟩, U=v−m and z′=z+kbU. F3194 applies when b≥0 and b‖k‖²≤1. Its inequality follows by dropping b(v+m)²/2+b(1−b‖k‖²)U² from the available energy.

    ‖z′‖² + bU²/2 ≤ ‖z‖² + 2b v².

For the actual nearest integer innovation set v=gV+δ with δ the realized rounding error in [−1/2,1/2]. This applies to the already defined trajectory. Within each band, add the inequalities and use every intervening decay, including the two boundary decays. For an empty band use x=rh, y=h with r≥1. F3193 then bounds Σ bU² by 4Σ b(gV+δ)² over the sequence. Consequences for a population of exceptions require a lower gate bound, a different coding of weak writes or a different gate split. A small aggregate is not a replacement for an exact exception check. All original character bounds and the [causal lift](I0400-delta-lift.md) remain necessary.

## Alternatives and tests

F3195 distinguishes M=510 and 511 at W=9,H=256. The [counterexample and matched conditional moments](../observations/O0185-band-energy.md) test this boundary. The unmodified schedule can have negative symmetric energy. A canonical representation of the same P may already change the live set. Use the smaller table only as a new numerical candidate. Check the phase source, increment rule, first scale and all cutoffs, including ties and jumps during renormalization. Both safe tables preserve the scalar divisor range of [I0423](I0423-window-radix.md). A sensible next comparison prices the saved high limbs after counting exceptional addresses and their consistency checks. A [compact alternative kernel](../events.md) in E03315 pays a second separable term, which is hard to justify while the original kernel admits an inexpensive table change.

[Axiom inspection](../../bench/akita-opening-chain/results/band-energy/axioms.log) covers the formal steps. The derivation interpreting the actual integer schedule as a sequence of band budgets is mathematical. It does not include implementation, a field-lift proof for a new quantizer or a speed measurement.
