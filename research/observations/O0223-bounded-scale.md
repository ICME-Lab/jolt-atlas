---
id: O0223
from: [I0432, I0471, I0501, I0509, I0511, I0513, F3429, F3454, F3455, F3456, F3457, F3458, O0188, O0220, E03615, E03616, E03617]
keywords: [integer normalization, Qwen3-0.6B, complementary endpoints, lower multiplier, public displacement, row error]
---

# A lower multiplier leaves 9009 wide rows with a separable numerator

Use the [fixed Q10 replay](O0220-reverse-scale.md) with all 493910016 sites of 482334 rows across ten cases. Apply each rule at the same X with u=32. The reference for error is 64Xg/√(4S+4295). The [integer replay](../../bench/akita-opening-chain/research/bounded-scale/README.md) checks the overlap with all four corresponding previous measurements. See [per stage](../../bench/akita-opening-chain/results/bounded-scale/fixed.csv) and [per case and pooled](../../bench/akita-opening-chain/results/bounded-scale/fixed-summary.csv).

| Rule | q<B rows | q>B rows | Index bytes | Forced sites | Peak row error before rounding | Peak row error after rounding | RMS per site |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ceiling | 0 | 481965 | 61776000 | 15595928 | 5.765 | 10.957 | 0.28898 |
| Bounded floor | 472801 | 9009 | 1237632 | 1857761 | 6.092 | 11.200 | 0.28922 |
| Dense | 0 | 450 | 57600 | 85946 | 47.087 | 47.940 | 0.29077 |
| Nonadjacent | 0 | 561 | 213248 | 468570 | 19.224 | 21.699 | 0.29356 |
| Mixed | 0 | 450 | 57600 | 85946 | 47.087 | 47.940 | 0.29418 |
| Rank switch | 0 | 561 | 156288 | 399546 | 11.410 | 15.050 | 0.29345 |

The [bounded floor](../intents/I0513-bounded-scale.md) retains the single row and column coefficient product. It spends a second range factor on at least the 472801 short rows in this construction. On p1001 alone, 1074 of 58368 rows are wide and the displacement payload is 146688 bytes. Rank switch needs 15744 bytes there and uses a rank-one coefficient only on 51 rows. It keeps one factor on every site.

All X, Y and consecutive X high magnitudes stay within 127. In this replay a replacement output never feeds the next stage. The figures omit the projections, histograms, high corrections and all other proof costs. They do not establish predictive quality or a timing improvement.
