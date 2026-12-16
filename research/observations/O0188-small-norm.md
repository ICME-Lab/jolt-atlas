---
id: O0188
from: [I0146, I0147, I0161, I0412, I0468, I0470, I0471, F3222, F3223, F3224, F3225, F3226, F3227, F3228, F3229, F3230, F3231, F3232, F3233, O0005, O0186, O0187, E03346, E03347, E03350, E03351, E03357, E03358]
keywords: [Qwen3-0.6B, RMSNorm, single residual, nonadjacent form, sparse offset, Q10, local error, Akita, signed source profile]
---

# The signed gain expansion kept a single short remainder accurate

At the same 434,141,184 scalar sites as [O0187](O0187-guarded-norm.md), evaluate each normalizer at the original integer X and g. Compare with 64Xg/√(4S+4295) in binary64. All outputs use the common Q10 integer unit. The extra p1001 run is separate. No candidate supplies inputs to later stages in this replay.

| Rule | Divisor | RMS | Peak absolute | Above one | Different from old |
|---|---:|---:|---:|---:|---:|
| Q10 original | 2²⁴ | 1.078663 | 2949.049 | 20,339,655 | 0 |
| Direct reciprocal root | 4294639621 | 0.288441 | 12.373 | 101 | 51,356,729 |
| Odd gain factor at large stride | 4294639621 | 0.288411 | 0.599 | 0 | 51,356,647 |
| One scalar times gain | 65437 | 199.787321 | 29273.922 | 285,171,862 | 331,780,669 |
| Odd gain factor | 65437 | 2.688309 | 63.553 | 94,695,972 | 164,815,871 |
| Balanced radix 64 | 65437 | 0.573961 | 14.414 | 23,316,464 | 84,277,257 |
| Dense, no high offset | 65437 | 0.291297 | 59.235 | 79,738 | 51,511,911 |
| Dense | 65437 | 0.289043 | 0.748 | 0 | 51,465,913 |
| Nonadjacent | 65437 | 0.290600 | 1.416 | 3,485 | 51,706,429 |

All short variants except the indicated control apply the [sparse high offset](../intents/I0471-small-norm.md) at 1,029,586 sites. The old X corrections are inputs. No candidate needed a Y correction outside [−127,127]. At all 57 stages the largest absolute odd factor of a gain was at most 255. Nonadjacent mass peaked at five in each stage, with 10–17 occupied shifts. The [individual records](../../bench/akita-opening-chain/results/small-norm/steps.csv), [gain structure](../../bench/akita-opening-chain/results/small-norm/gains.csv) and [summary](../../bench/akita-opening-chain/results/small-norm/summary.csv) also include counts per input.

At p1001 the grouped dense matrix has 11,730,944 row and gain pairs. The nonadjacent representation uses 718,848 public row and shift scalars and 196,758 signed column terms. Both have 143,046 offset terms. The two short ranges, 65,536 and 65,437, need their own frequency accounting. The analysis omits the cost of deriving the matrix and projecting it in a proof.

## Standalone source schedules

Using [the same signed contract](../../bench/akita-opening-chain/research/small-norm/README.md) and fixing the opening basis log at three, compare one group with 171 signed polynomials to one with 114. Each polynomial covers one 1024-wide stage at the specified height. The root has one chunk. At height 1024 the [estimated](../../bench/akita-opening-chain/results/small-norm/prices.csv) root output length falls from 21,106,432 to 14,108,416. The estimated setup element count goes from 3,852,288 to 2,568,192 and estimated payload from 79,227 to 79,110 bytes. The estimates exclude other authenticated groups, full reductions, range counts and the high directories.

Among [six validated roots](../../bench/akita-opening-chain/results/small-norm/profiles.csv) the largest recomposed bound was 1,108,343,775 at κ=102. This fits the single-word test. For the larger primes the loose 2⁵⁷ adjusted numerator estimate in I0470 is insufficient on two profiles. The sharper calculation in E03357 gives 2⁵⁶ for those expressions. Catalog generation and arithmetic replay establish neither proof timing nor the inference quality of a model that consumes the new outputs.
