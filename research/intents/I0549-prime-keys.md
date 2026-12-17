---
id: I0549
from: [I0001, I0049, I0296, I0468, I0469, I0472, I0473, I0475, I0524, I0527, I0531, I0537, I0545, I0548, F2071, F3199, F3236, F3237, F3239, F3240, F3257, F3544, F3545, F3546, F3547, F3548, F3569, O0240, E03705, E03724, E03841, E03850, E03854, E03855]
keywords: [Akita, weak opening, prime radix, independent multipliers, negacyclic ring, tuple lookup, signed digit, divisibility, coefficient packing]
---

# Can a second modulus rescue the crossed triple keys?

In [the first screen](../observations/O0240-weak-pairs.md) independent multipliers could make a three-way radix too large to lift through the base characteristic. At the same time two stationary residue classes prevented placing all three coordinates in one physical word at some heights. Use the [secondary prime](I0472-packed-division.md) on the radix of the proof key itself. The model and its rounding are unchanged.

## Lift once and cancel in a second ring

Let P=2⁶⁴−59 and Rₚ=(ℤ/P)[X]/(Xⁿ+1). Use a second characteristic q and the corresponding ring R_q. One tuple lookup matches each mixed key Σⱼqʲvⱼ against a table of mixed integer representatives r. Each j has an aligned word of n coordinates. Bind every position, including padding. Assume the same matched tuples supply all coordinates at the [surviving certificate](I0473-weak-checkpoint.md).

For each j a weak multiplier αⱼ gives a discrepancy eⱼ representing αⱼ(vⱼ−rⱼ) in Rₚ, with integer coefficients bounded by Bⱼ=Zⱼ+LⱼMⱼ. Here Z bounds the recomposed response, L the multiplier mass and M the matched coordinate. Choose a common unit g by multiplying one α per distinct certificate. Form fⱼ by integer negacyclic convolution of eⱼ with the missing multipliers. If those multipliers have product of masses Aⱼ, then |fⱼ|≤AⱼBⱼ coefficientwise. Require

    Σⱼ qʲ Aⱼ Bⱼ < P.

The matched equation times g now gives the exact integer vector Σⱼ qʲ fⱼ=0. Reduce it in R_q. The missing factors in f₀ cancel there whenever each is a unit in R_q. This gives e₀=0 in R_q. If B₀<q, coefficient decoding gives e₀=0 over the integers. Thus f₀=0 as well. Divide the remaining integer vector equation by q and repeat. The last f is zero directly, so its original discrepancy needs no radix bound. Cancel g in Rₚ for every coordinate.

The key change from [the original lifting test](I0527-weak-pairs.md) is the condition Bⱼ<q on each eliminated digit before the extra convolutions. A bound on the full crossed sum is still essential. The argument works with signs. A nonzero polynomial with coefficients divisible by q can obstruct a careless substitution of a composite radix. For n a power of two at least four, q prime and q≡5 modulo 8, [F3239](../Akita/PackedDivision.lean) supplies the unit if the individual mass squared is below q. Apply it to each missing multiplier, even when the mass of their product is much larger. The same condition at P gives the final unit.

## One radix for the observed six-bit profiles

Take q=306877 and ι=128564 with ι²=−1 modulo q. For the [isolated schedules](../../bench/akita-opening-chain/results/weak-pairs/room.csv) the mass bound is 62. The table gives a uniform B and missing factor bound A for each of the three coordinates. The height column is log₂ of the input length.

| Height | B | Distinct multipliers | A | A·B·(1+q+q²) |
|---:|---:|---:|---:|---:|
| 16 | 34751 | 3 | 3844 | 12580004035222279908 |
| 18 | 300919 | 2 | 62 | 1756998514906998846 |
| 20 | 34751 | 3 | 3844 | 12580004035222279908 |

At height 18 put two coordinates on two [stationary residues](I0475-orbit-divisor.md) of one word and the last in a different word. With three independent multipliers the sufficient bound fails there. Even three byte-sized coordinates pass at heights 18 and 20 with two multipliers when the dictionary is sufficiently small. The interval product, projection costs, alignment and physical schedule remain application obligations. For instance [the five-bit direction](I0548-rectangular-stride.md) has exactly 65536 tuples. An arbitrary byte triple would have 2²⁴. The numerical example uses actual source caps for three physical coordinates. A virtual affine substitution needs its own bound.

This implication requires the same coefficient order and ring on all words in the calculation. It does not establish the weak certificates, produce the histogram matches, validate Fiat–Shamir, guarantee privacy or measure an inference proof.

[F3695–F3703](../Akita/PrimeKeys.lean) and the [axiom audit](../../bench/akita-opening-chain/results/prime-keys/axioms.log) establish the detection invariant, extraction of all matched components, concrete prime, unit and lift inequalities. The second modulus enters the proof of the implication only. No witness or verifier operation in that extra ring is required.
