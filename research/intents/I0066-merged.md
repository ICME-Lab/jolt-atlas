---
id: I0066
from: [I0050, I0063, I0064, I0065, F0072, F0074, F0075, F0076, F0087]
keywords: [signed selectors, table merging, colex rank, exponential tail bound, response digits]
---

# Do 3 response digits suffice when merging 2 signed tables?

Use [8 signed choices](I0065-signed.md) to merge 2 original tables of 2²⁵ rows into 1 table of 2²⁶ rows. Each table still has 2²⁹ logical coefficients. Allocate the last half-table as well. In the [Qwen3 v16 configuration for 1,024 tokens](../../bench/akita-opening-chain/results/qwen3-v16-schedule-1024.log), we can merge 17 tables into 9. Take D = 1,024, P = 2,048, B = 256, s = 128.

## Verified bounds

Consider the [sampling rule](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-challenges/src/sampler/stream.rs#L665-L713) without rejection. Each block selects 31 of 128 positions. Assume the rank Σⱼ binom(iⱼ,j) of the positions i₁,…,i₃₁ in ascending order equals a uniform 98-bit value. The signs of all 31 terms are independent uniform bits independent of that value. Draws in different blocks are also independent.

The [Lean counting and probability proof](../Akita/Merged.lean) derives injectivity of the position set encoding and the following containment from the rank formula. The maximum position is at most 126. If 126 occurs, all remaining positions are below 123. Thus the number of ranks containing a given position satisfies these bounds.

- For 126, at most binom(123,30).
- Otherwise, at most binom(125,30) + binom(122,29).

Both are at most 2⁹⁶, so the occurrence probability is at most 1/4. Among the 16 positions that could reach each output, the expected number k that actually reach it is at most 4. Each contribution is −1, 0, or 1. The same bound accounts for selected signs and negacyclic reversal.

With exponential base 6/5, the sign average is (61/60)ᵏ. For k ≤ 16 this is at most 1 + 19k/1,000, giving an exponential expectation per block of at most 269/250. The [multiple-block theorem](../Akita/Orbit.lean) bounds the probability that any of the 9 × 2,048 × 1,024 coefficients in 9 tables has absolute value at least L by the expression below. Independence among output coefficients is unnecessary.

```
2 × 9 × 2,048 × 1,024 × (269/250)^256 × (5/6)^L
```

| Response reconstruction | Representable interval | L | Expression value | Proved bound |
|---|---|---:|---:|---:|
| a + 8b + 64c | [−292,219] | 220 | 0.01999723 | 1/50 |
| 36 + a + 8b + 64c | [−256,255] | 256 | 0.00002822 | 1/32,768 |

These bounds cover only selector tables for 1 draw with fixed valid inputs. Even if all 9 tables fit in 3 digits, other groups may fail with the same nonce. With correction, add the public constant to [both inner and opening checks](I0060-substitution.md). The diameter of the response range remains 511. Without correction we can keep the current reconstruction formula.

## Data passed between stages

Using the [actual length formulas](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/witness.rs#L1020-L1052), per table we take response Z as P × D × response digit count, inner image digits T as B × D × 22, and partial evaluation E as B × s × 2 × 22. Keep rank 1, extension degree 2, and 1 chunk throughout the comparison.

| Selector tables | Z | T | E | Total |
|---|---:|---:|---:|---:|
| Original 17 tables, 4 digits | 142,606,336 | 98,041,856 | 24,510,464 | 265,158,656 |
| Rearranged 16 choices, 17 tables, 3 digits | 106,954,752 | 98,041,856 | 24,510,464 | 229,507,072 |
| Signed, 17 tables, 128 blocks, 3 digits | 106,954,752 | 49,020,928 | 12,255,232 | 168,230,912 |
| Signed, 9 tables, 4 digits | 75,497,472 | 51,904,512 | 12,976,128 | 140,378,112 |
| Signed, 9 tables, 3 digits | 56,623,104 | 51,904,512 | 12,976,128 | 121,503,744 |

Merging into 9 tables alone saves 124,780,544 digits. Using 3 digits saves another 18,874,368. The total difference of 143,654,912 digits is 51.375 MiB when tightly packed at 3 bits each, about 48–50% of the original first-stage digit count. This excludes rounding at later stages, quotient space, other groups, proof bytes, and peak workspace. Use in a recursive schedule remains unverified. Reads of already sparse indices at one index per digit and additions of 31 terms per nonzero do not decrease by this proportion.

## Full-size integer checks

The [results](../../bench/akita-opening-chain/results/qwen3-signed-selector.csv) cover 1 table. Both layouts used the same randomness. For row t, the adjacent layout uses coefficient 8t+j, while the shift-aligned layout uses 64⌊t/8⌋ + 8j + (t mod 8). Failures count trials with at least 1 coefficient outside the ordinary 3-digit range.

| 4-bit input | Trials | Adjacent range | Failures | Proposed range | Failures |
|---|---:|---|---:|---|---:|
| Qwen3 rounding residuals | 8 | [−209,199] | 0 | [−177,167] | 0 |
| All 0 | 8 | [−190,196] | 0 | [−104,77] | 0 |
| Uniform | 2 | [−155,170] | 0 | [−158,156] | 0 |
| 0 or 15 | 8 | [−446,460] | 8 | [−164,165] | 0 |
| 0 or 8 | 8 | [−310,280] | 8 | [−175,161] | 0 |

- For Qwen3 we extracted 2²⁵ values each from the [existing example and README inputs of I0058](I0058-token.md) using the [procedure of I0062](I0062-selector-orbit.md) and concatenated them in that order. SHA-256 was `14bd4ef673ced419e77434650bf3dc2283f42e8eddd8208b8dc3134e5746a4bf`. Combining different inputs tested the dimensions without reproducing the order in an actual proof.
- Sampling, synthetic inputs, and independent negacyclic product checks also followed I0062. For binary synthetic inputs we multiplied the highest bit after updating by 15 or 8. Only the all-zero test used one position because the same ring occurs at all positions. partial_check compared multilinear evaluations including signs before and after swapping positions.
- In the adjacent layout, a total of 15,726 coefficients for 0 or 15 and 278 for 0 or 8 exceeded the ordinary 3-digit range. All trials fit in 4 digits. The sum of squares sometimes increases, so norms other than the infinity norm require separate evaluation.
