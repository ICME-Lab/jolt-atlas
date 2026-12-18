---
id: I0680
from: [I0001, I0306, I0310, I0311, I0408, I0410, I0679, F2156, F2732, F2733, F2734, F4668, F4672, F4677, F4682, O0362, E04788, E04789, E04790, E04791, E04792, E04793]
keywords: [centered representative, short high digit, radix 24, digit convolution, output bias, Akita, template certificate, exact capacity]
---

# Does the actual range of the high public digit recover the last unit?

[The independent-box study](I0679-bias-window.md) gives a 2848-unit guarantee for a static correction that vanishes at recomposition. Its tight counterexample treated every public digit as an arbitrary integer in [−12,11]. But the most significant of the fourteen digits of a centered representative modulo 2⁶⁴−59 ranges only from −11 through 11. Keep the other thirteen digits unrestricted. Does a zero correction exist uniformly for total absolute weight mass 2849?

Use three weight places, fourteen public places and sixteen product places, all at radix 24. Take total absolute masses L₀,L₁,L₂ at the weight places. At output degree h a weight digit at j sees the public digit h−j. Outside the fourteen places use zero. It suffices to work with an independent box at each degree. No dependence between the publicly chosen scalars is needed. Assume the physical source accepts the signed interval [−32768,32767].

The new freedom is at the ends of the product. Seek a short list of independently checkable corrections. A positive result changes the coefficient bound in a specific registered action. It does not establish the admission of a full compiled layout, the cost of authentication or the runtime effect.

## Four arithmetic certificates

For absolute mass exactly 2849 let a denote the first allowed bias when all weight places see the full digit box. By F4668 and F4670, −1429≤a≤1420 and the interval is [a,a+8]. Define Gₙ=(24ⁿ−1)/23. Seek thirteen digits dᵢ between 0 and 8, a low adjustment v, a high word T and a multiplier k satisfying

    v + a Gₛ₊₁₃ + 24ˢ Σᵢ 24ⁱ dᵢ + 24ˢ⁺¹³ T = k (2⁶⁴−59).

[F4683–F4688](../Akita/BiasTemplates.lean) give the following four profiles valid for every a.

| s | Bound on absolute v | Bound on absolute T |
|---:|---:|---:|
| 0 | 0 | 18,467,044 |
| 1 | 4,252 | 36,803 |
| 2 | 687,782 | 1,428 |
| 1 | 74 | 640,043 |

For the first profile the certificate contains k for each a, stored as consecutive 21-bit integers with 2²⁰ added. For each other profile take c between −11 and 11 with a=c+23t. The certificate contains just (k,v) for each c. Translating from c to a adds t to v and subtracts t from T, since 23Gₙ=24ⁿ−1. Here |t|≤64. In either case Euclidean division recovers the remaining digits and high word, including for negative k. Each numeric certificate is checked by ordinary Lean kernel reduction. The [independent calculation](../observations/O0363-centered-top.md) explains the search and the slack available in the different cases.

## From the profiles to a product

[F4689–F4694](../Akita/BiasBlocks.lean) pack either end by repeated interval addition. When a lower digit admits at least 24 consecutive choices, adjacent higher digits produce overlapping or touching intervals of sums. For the weight place j let its total absolute mass be Lⱼ. The ordinary lower and upper debits are 11Lⱼ plus the positive and negative masses respectively. They sum to 23Lⱼ. At h=j+13 both become 11Lⱼ. Outside the support j≤h≤j+13 both are zero. The safe interval is the signed word interval with these debits removed.

[F4695–F4698](../Akita/BiasCapacity.lean) show that these intervals accommodate the numerical profiles. At total 2849 put K=L₀+L₁ and R=L₁+L₂. Every position through 14 contains [a,a+8]. The first two positions extend this interval by at least 11R and 11L₂ on each side. Position 13 has width at least 8+L₀, position 14 at least 8+K, and position 15 contains [−1428−11K,1428+11K].

- If K<15, absorb the low adjustment in the first two positions, using L₂≥2835. Place T in the last position.
- If 15≤K<2300, adjust the first position only, using R≥550. Combine the final two positions.
- If K≥2300 and R≥7, combine the final two again, now with much more room but only 77 units needed in the first.
- If R<7, make no low adjustment. Combine the final three, using L₀≥2843.

For a smaller total, pad the analysis at place zero and remove the added contributions. This can only relax the bounds. The weights themselves do not change.

## Exact statement

[F4699–F4703](../Akita/CenteredAction.lean) connect the interval argument to [the actual convolution](../Akita/DigitAxis.lean). For any finite number of features, any signed weight digits of total mass at most 2849 and modulus p=2⁶⁴−59 for the output field, fix one correction vector before the input. Every vector of centered representatives has a legal fourteen-place expansion. Its corrected sixteen-place product fits the signed interval and recomposes modulo p to the exact unshifted dot product. The most significant input digit cannot be −12 because even the largest possible contribution from all lower digits would leave it below the smallest centered representative.

This is an arithmetic result for a fixed layout. The static aligned image and its authentication from [I0679](I0679-bias-window.md) still need to be charged. It is important to preserve the full signed word range, the specified base, the point of recomposition and the digit convention. The field read gives no automatic guarantee for a consumer of the individual unshifted coefficients.
