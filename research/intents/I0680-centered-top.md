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
