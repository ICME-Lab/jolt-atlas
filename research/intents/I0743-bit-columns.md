---
id: I0743
from: [I0202, I0207, I0218, I0350, I0351, I0626, I0723, I0740, F1333, F2285, F4272, O0057, O0312, O0394, E05298, E05299]
keywords: [range product, column count, binary integrity, monic polynomial, proof of work, CUDA, Fiat-Shamir]
---

# Can a separate low-degree count test remove one complete word product?

The current mixed alphabet uses two independent affine dummy trials. The padded degree (65536+1048576)(2³²−1) is much larger than the actual 2³¹ occurrences. A single draw against this padding has an unattractive work price. Keep the existing commitment to every bit plane. Change the second count tree without paying for the second word traversal.

## Two different count copies

Bind one public integer kⱼ per bit position j=0,…,31 counting the ones over both typed dictionaries. Each lies in [0,A] with A=1114112. Check Σ 2ʲkⱼ=N as integers. Bind every private field digit dⱼₐ in the existing source before the guarded draw (z,r). In the count tree use these two leaves

    1 + (z−a−1)dⱼₐ
    r−dⱼₐ

for each public typed key a. Check the product of the second leaves at each j against r^(A−kⱼ)(r−1)^kⱼ. If any digit column differs as a multiset from the claimed binary column, choose one such column before seeing the draw. At most A choices of r survive. No factor 32 is required. Otherwise each nonzero digit represents 2ʲ actual copies of its own dictionary key. The recombined first product has exactly N factors. Compare this with the two ordinary word roots per 2³⁰-word slab at one shift z. A false multiset gives at most N choices of z. The argument has no division or requirement for nonzero factors.

Keep the same last six count coordinates. At copy coefficient u, the leaf is 1−u+ur + d[(1−u)(z−a−1)−u]. Charge the signed commitment opening and both split dictionary terminals. A false terminal proof does not imply a true single-pole equality and has its own reduction ledger.

## Cost per ideal query

Use one domain-separated SHAKE query containing the committed prefix and all kⱼ plus a nonce. Consume an independent zero-work predicate first and sample the two field elements and fresh chaining state from disjoint outputs. The 24-bit predicate prices only this local comparison at 120 bits per fresh ideal query under [F1333](../Akita/ShiftWork.lean). It changes the single-interaction bound, latency distribution and disclosure of the bit totals. Revisit [I0607](I0607-work-factor.md) before combining with any other term. Neither the deployed hash nor native extraction nor overall proof security follows from this local model.

Test under an independent wire domain. The public header can stay common to both lanes. Each lane must have a separate work answer absorbed into its own continuation. Require identical reported predictions, altered-input rejection, independent decoding and complete GPU timing including the guard search. Preserve the two-pole path as a control.
