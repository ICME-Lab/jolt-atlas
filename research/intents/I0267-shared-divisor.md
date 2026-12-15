---
id: I0267
from: [I0001, I0092, I0144, I0150, I0168, I0180, I0183, I0244, I0264, I0266, F0058, F0648, F0649, F0652, F0704, F1723, F1724, F1725, F1727, E02174, E02175]
keywords: [integer division, shared denominator, virtual remainder, range proof, signed high digit, overlapping intervals, weighted lookup, attention]
---

# Can two complementary slacks share a single signed interval?

## The general integer problem

Let several channels require 0 ≤ x < M with one positive integer M per row. For example take M=2Z and x=2N+Z−2Zo with numerator N, denominator Z and rounded output o. This is the nearest quotient with ties toward positive infinity, even when N is negative. The method also applies to any affine integer remainder X−Mo and to closed intervals after translating the left endpoint to zero.

Choose a public radix B with 1 ≤ B ≤ M. Fix a row integer Q>0 before the lookup challenges. Use just two representations

    0 ≤ r < B
    (k,b,Q) with 0 ≤ k < Q and b=0, or −Q ≤ k < 0 and b=1.

Define the low read virtually by r=x−Mb−Bk. The first branch covers [0,BQ), the second covers [M−BQ,M). Their union is exactly [0,M) when BQ ≤ M ≤ 2BQ. For soundness only BQ ≤ M is needed. For completeness the upper inequality avoids holes. Endpoints matter at negative half-integer ties. Incorrectly ignoring the lower condition can admit both x=−1 and x=M. A fixed Q cannot accommodate widths whose ratio exceeds two without changing some other resource.

## Charge the common row

For u=⌊M/B⌋ choose the largest power of two Q ≤ u. The row test itself can use precisely the same two types, with k₀=u−Q, b₀=0 and r₀=M−B(Q+k₀). This enforces BQ ≤ M < 2BQ. The signed table for Q in {1,2,…,2ᵉ} with powers only has 2(2ᵉ⁺¹−1) entries. A single coordinate table indexed by the exact row width would instead require a sum over the entire width range. The construction also works with any authenticated selection of allowed values of Q covering the required widths. A power-of-two choice only controls table size.

All low reads can be multiplied by a fixed positive integer s with the low table changed to [0,sB). This common multiplier applies to the full integer expression. Establish bounds on each term and rule out modular wrap before dividing by s. A prover cannot rely on the host type of a signed Akita source to establish the lookup range. Row Q and k₀ and all channel k,b must be bound to the same source as the inference claims before tagging the keys, either directly or by an independently proved construction. A valid row Q at one time cannot substitute for a different row.

## What survives a projection?

For a weighted average Nᵢ=Σⱼ eⱼ Vⱼᵢ with Z=Σⱼ eⱼ,

    rᵢ = 2Nᵢ + Z − 2Z(oᵢ+bᵢ) − B kᵢ
    r₀ = 2Z − B(Q+k₀).

After projection use the [Q10 value identity](../Akita/Quotient.lean) on o+b. The row contribution changes the coefficient of Z. It introduces no product between a secret bucket and a per-pair exponential. Recombine o+b at the same feature point, retaining o for the following linear layer. In the [mirrored layout](I0264-causal-maverick.md), the 4096 contribution of the omitted maximum must use the same modified output. Only the per-row projection and per-channel k, b, o projections remain to be bound to Akita. For another rounding convention derive its integer interval first.

## Two different scales

At 1024 positions with a peak weight 4096, M is between 8192 and 8388608. B=8192 and s=4 permit the existing 32768-row table. With peak 127, M is between 254 and 260096. B=128 and s=512 permit a 65536-row table. In both cases Q≤1024. The peak must be attained and all weights must be nonnegative integers. If the weight at the chosen maximum were not known to be positive, the proof of the common lower bound would have to change.

Measure comparisons per active scalar and per row separately. The [paired test](I0183-slack-carries.md) already stores two high words together or sparsely on some Q10 inputs. The [fourth domain](I0264-causal-maverick.md) has 40 difference roles and 20 slack roles. Two tests per channel with two more per row reduce its live work to 50 + 5/64 roles. The fully padded 64-role product domain has the same size. The two signed channel fields substitute for two high words. Claim neither a smaller signed source nor a faster proof without further work.

## What is proved

[The integer statements](../Akita/SharedDivisor.lean) characterize the image, the separate necessary and sufficient endpoint conditions, a fixed-width obstruction, the row proof, dyadic existence and transfer to nearest division. The modular theorem assumes 0 < Z ≤ 2²⁴, |N| ≤ 2⁴⁷, |o| ≤ 2²³, 0 < B ≤ 8192, 1 ≤ s ≤ 512 and validated signed keys with 1 ≤ Q ≤ 1024. These assumptions suffice for each of the two examples. The power-of-two restriction reduces table size. The soundness implication itself uses only the bound on Q. The projection proof reuses F0704. The [axiom report](../../bench/akita-opening-chain/results/shared-divisor/axioms.log) covers all twelve propositions. Authenticating the table, tying the fields to the correct row and proving arithmetic outside this relation remain separate obligations.

[An alternative with a variable stride](I0268-interval-stride.md) uses one signed high source. Its private row parameters carry additional proof obligations.
