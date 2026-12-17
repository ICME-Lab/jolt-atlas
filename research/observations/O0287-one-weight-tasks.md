---
id: O0287
from: [I0576, O0258, O0278, E04110, E04111, E04141, E04167, E04169]
keywords: [Qwen3-0.6B, one weight, Q12, clipping, GSM8K, integer inference, paired evaluation, autoregressive generation]
---

# Clipping one O weight changed 783 streams and 129 grades

Repeat [the 1063-question run](O0258-short-prefix.md) at seed 2979 with non-thinking decoding, temperature 0.7, top 20 then mass 0.8 and a 512-token limit. Change only layer 5 O[13,700], measured in units of 1/4096 as in [the fixed-history experiment](O0278-one-weight.md). Each variant generates against its own history. All questions remain in the denominator. A strict pass requires a stop and the correct numeric value in the last simple box. No integer run exceeded the address range.

| Integer | Strict passes | Gains | Losses | Change in points | Paired 95% interval | Identical streams |
|---:|---:|---:|---:|---:|---:|---:|
| −2432 | 660 | 0 | 0 | 0 | — | 1063 |
| −2048 | 677 | 73 | 56 | +1.60 | [−0.47, +3.67] | 280 |
| −384 | 659 | 67 | 68 | −0.09 | [−2.26, +2.07] | 277 |
| 0 | 649 | 63 | 74 | −1.03 | [−3.20, +1.13] | 283 |

The unedited integer run supplies the reference in every row. BF16 obtained 653 passes. The [paired intervals](../../bench/akita-opening-chain/results/one-weight/quality.csv) use exact percentiles of the empirical paired resampling distribution. The [audit](../../bench/akita-opening-chain/results/one-weight/audit.log) redecoded the streams and recomputed those limits against both references.

For the clipped model the first differing token among the changed pairs had median position 64. In 967 pairs with two stopped numeric answers, 753 values agreed, including 482 pairs with changed streams. [The stream comparison](../../bench/akita-opening-chain/results/one-weight/streams.csv) distinguishes output identity from equal answers and equal grades. On this reused panel, all three intervals include zero. The experiment establishes neither equivalent quality nor a gain from clipping. [Exact recentering](O0277-axis-offsets.md) remains available when preserving all decisions matters.
