---
id: I0416
from: [I0392, I0397, I0398, I0399, I0400, I0401, I0406, I0415, F2674, F2676, F2694, F2695, F2696, F2765, F2769, F2771, E02867, E02869, E02872, E02873, E02875, E02879]
keywords: [Gated DeltaNet, transported error, quantization, rank one, discrete least squares, key alignment, carry]
---

# Which part of a rounding error can the next key cancel?

A scalar correction on the previous key p cannot in general correct an error on the new key k. Use the [midpoint of the two stored words](I0415-clock-carry.md), which is a multiple of 16384. A single small integer m per head and step sets the correction on all value channels. This leaves each write rank one.

## Error equation on a fixed stream

Use one value channel, physical decay α, gate β and drive f=βV. Let A=I−βkkᵀ, with ‖k‖≤1 and 0≤β≤1. Let x be the candidate state and y the reference with the same data and clock and no rounding. First omit expiration. Write r and s for the preceding and current midpoint divided by their own divisors. Let δ be the lost normalized tail, with |δ|≤2⁻²⁵. The normalized feedback is αλr. Then

    x′ = αAx + k(f+αλr−s−δ)
    y′ = αAy + kf
    w  = x−y+pr
    w′ = αAw + αr(λk−Ap) − kδ.

F2773 proves the identity. The key defect is v=λk−Ap. A is nonexpansive, so F2780–F2782 give a scalar allowance from zero initial state and zero preceding residue

    R′ = |α| R + |αr| ‖v‖ + |δ|,       ‖x′−y′‖ ≤ R′+|s|.

Use |r|≤1/2 if the realized magnitude is unavailable. For expiration, compare first to the unexpired path with the same realized drive perturbations using [I0401](I0401-delta-forgetting.md), then apply the bound above. The unexpired path need not recompute the residues. Pay for clock, input and final query differences separately.

## A bounded coefficient chosen once per head

Take the integer radius L=128 and J=256. Use the [I0399 clock](I0399-delta-clock.md) and an exponent jump j. If j>12 use m=λ=0. Otherwise put d=2ʲ/L² and M=1/d. If H is the preceding signed midpoint in numerator units, add m(H/16384) before division and set λ=dm. For |m|≤M, F2779 keeps this in the half-unit bound of F2769. The odd integer H/16384 is 2(32768h+a)+1 in terms of the stored words. Its coefficient m can replace the shifted scalar in the projected read of F2770. This consumes a causal product and an authenticated predecessor read.

Let K′=Lk, K=Lp, G=⟨K′,K′⟩, D=⟨K′,K⟩ and b=Jβ. For G=0 the new key cannot use a carry. Choose zero. Otherwise take the nearest integer to R/H₀ clipped to [−M,M], with ties upward, where

    H₀=JG·2ʲ,    R=(JL²−bG)D.

Indeed for candidate multipliers u and v the difference in squared defects is

    d(u−v)[d‖k‖²(u+v) − 2(1−β‖k‖²)⟨k,p⟩].

Thus for a feasible m, require H₀(2m−1)≤2R unless m=−M, and 2R<H₀(2m+1) unless m=M. [F2774–F2777](../Akita/CarryAlignment.lean) prove the comparison, optimality and tie choice. Varying m changes future residues as well. This is a local guarantee, and the objective does not minimize the final trajectory error.

For a pair of unit keys p=σk with σ in {−1,1}, use λ=σ(1−β) to make the defect zero by F2778. For jumps through six this is representable because m=σ(256−b)·2^(6−j). Starting from a blank state, the first predecessor has r=0. With only these transitions, no expiration and the stated rounding rule, the bound after T steps is 1/2+T·2⁻²⁵ update units. Arbitrary keys can behave differently. When p and k are orthogonal the optimal coefficient is zero even if p recurs two steps later.

## Costs to retain

G and D are computed once for each physical key head. Other fields can vary between value heads using that key. With the stated caps, H₀≤2³⁴, |R|≤2³⁶ and H₀M≤2³⁶. The comparisons fit the 64-bit prime after the indicated lifts. An implementation still needs range checks on m, a clock jump and its cap, bounds on keys and gates, the two endpoint branches, a zero-norm branch and the shifted physical-key dot product. These are independent of the number of value channels per head. The two-word midpoint is available only in the specified layout. Keeping a cache and performing residual correction in inference have costs of their own.

[Statements](../Akita/CarryAlignment.lean) and [axioms](../../bench/akita-opening-chain/results/carry-alignment/axioms.log) isolate the algebra. The tests for actual geometry and base-model quality remain empirical.
