---
id: I0075
from: [I0050, I0063, I0066, I0073, I0074, F0047, F0080, F0141]
keywords: [Boolean encoding, response parity, binomial tail, signed digits, negacyclic convolution]
---

# Can the parity of responses to Boolean inputs give us another bit of headroom?

Encode bit b as S = 2b−1 and fill unused space with −1 as well. Suppose N = 31B signed terms contribute to a fixed output coefficient. Every term is odd, so the response Z is even whenever N is even. If h counts the terms where the random sign agrees with the input sign, then z = Z/2 = h−N/2 holds over the integers. The byte immediately after correction in [four simultaneous additions](I0074-bit-word.md) corresponds to h.

[Integer and field identities in Lean](../Akita/Scaled.lean) show that b(b−1) = 0 is equivalent to S² = 1 and that z = 36 + a + 8b′ + 64c with each digit in [−4,3] covers exactly [−256,255]. Add the public constant 36 when reconstructing the digits. Any region left at 0 violates the oddness assumption.

## Probability that an honest proof fits in three digits

Fix the positions first and draw each sign independently and uniformly. The input can be any fixed value. Even with negacyclic sign flips, h has a binomial distribution. The outputs need not be independent. The [counting argument in Lean](../Akita/BitCount.lean) uses the fact that the set of matches uniquely determines the sign sequence to bound the one-sided count starting at k = N/2+256.

```
Σⱼ≥k binom(N,j) ≤ binom(N,k) × (k+1)/(2k+1−N)
```

| Blocks | Responses | Numerical out-of-range probability per coefficient | Union bound over all responses | Lean bound |
|---|---:|---:|---:|---:|
| 128 | 15 × 2²⁰ | 4.014 × 10⁻¹⁶ | 6.32 × 10⁻⁹ | 2⁻²⁷ |
| 256 | 4 × 2²¹ | 8.981 × 10⁻⁹ | 0.07534 | 1/10 |

The kernel verified the integer inequalities in the rightmost column. They bound the probability of rejecting any group in the corresponding set on a single draw. They exclude doubled terms at s = 64 and the requirement that other groups pass simultaneously. The probability of accepting a false claim is a separate quantity.

In a [comparison using the same randomness](../../bench/akita-opening-chain/results/qwen3-bit-fold.csv), the numbers of coefficients exceeding three digits across all 36 trials were 135 for the original 0,1 encoding, 4 for halved signed responses and 0 with the additional correction of 36. The corresponding counts in eight Qwen3 trials with 256 blocks were 55, 2 and 0. All counts were 0 for 128 blocks, which gives us a reason to keep the usual representation there.
