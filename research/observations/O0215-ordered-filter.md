---
id: O0215
from: [I0479, I0481, I0492, I0500, I0503, F3275, F3276, F3277, F3399, F3400, F3401, F3402, F3403, O0195, E03554, E03557, E03558, E03575]
keywords: [ordered filter, virtual V/O, power of two, low word, integer quotient, directional bound, sparse support, projection]
---

# The uniform response cap depends on the projection shape even at fixed bytes

Replay the [full Q12 V/O arm](O0195-virtual-value.md) on the original 28 layer inputs of p1001, each 1024 positions by 1024 channels. Keep the registered head and value grids, mass 2¹⁶ or 2¹⁷ and final denominator D=2⁴⁰. The 29360128 updated states are the isolated X′ at those inputs, with a new signed low part at each site. This is a controlled panel. Changes do not propagate to the next layer.

[All layer records](../../bench/akita-opening-chain/results/ordered-filter/layers.csv) match the former numerator and output peaks. The largest update magnitude is 67777. There are 67488 nonzero state highs. Their maximum magnitude is 127 and the maximum change of a high is one. For the [ordered lift](../intents/I0503-ordered-filter.md) use the public channel caps and the permitted high changes, independent of these observed maxima. The largest preliminary low bound is 12861472, with 1024 times its square below P. The smallest allowed K across the [28672 layer-channel entries](../../bench/akita-opening-chain/results/ordered-filter/caps.csv) is 1957871.

## Three support draws per shape

Take b slots with m disjoint lanes. Choose the least w with binomial(b,w)≥2¹²⁸. A row sign and a w-element subset give its contribution. Use a single fixed cap for every coefficient. Of the [75 trials](../../bench/akita-opening-chain/results/ordered-filter/projections.csv) covering 25 shapes, 44 passed. Examples follow. The w column counts signed sums per original entry. Forming a row weight for a subsequent evaluation also visits w selected powers per row.

| Public bytes | b | m | w | Row weight terms | Worst peak | Passed |
|---:|---:|---:|---:|---:|---:|---:|
| 131072 | 256 | 128 | 30 | 6881280 | 3837434 | 0/3 |
| 131072 | 4096 | 8 | 14 | 51380224 | 1958496 | 2/3 |
| 262144 | 512 | 128 | 23 | 5275648 | 2434083 | 0/3 |
| 262144 | 1024 | 64 | 19 | 8716288 | 1951573 | 3/3 |
| 262144 | 2048 | 32 | 16 | 14680064 | 1564408 | 3/3 |
| 524288 | 16384 | 8 | 11 | 40370176 | 1133969 | 3/3 |
| 1048576 | 1024 | 256 | 19 | 2179072 | 1758086 | 3/3 |

No 131072-byte setting passed all three. At 262144 bytes, b=2048 costs 469762048 lane additions. Shapes with larger b can reduce those additions and place more work in the source direction. Consecutive coordinates are aligned and may have unequal energy. The [replay](../../bench/akita-opening-chain/research/ordered-filter/README.md) does not test a permutation, a differentiated cap or statistical completeness. Each failure needs a valid exact alternative. Count support generation, binding of the residuals, rank or polynomial tests, any canonical split, public disclosure and Akita openings before adoption.
