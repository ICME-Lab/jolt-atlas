---
id: O0210
from: [I0327, I0426, I0427, I0432, I0498, F2309, F2310, F2903, F3376, F3377, F3378, F3379, F3380, F3381, E03049, E03098, E03510, E03533, E03535, E03536]
keywords: [group17p10, exact plateau, address coverage, GSM8K, post hoc repair, paired bootstrap]
---

# Recovering the same finite table answers on the observed gap envelope

For [the saved trials](../../bench/akita-opening-chain/results/quality-confirm/items.csv) on 1,063 GSM8K main test questions beyond the 256-question pilot, group17p10 reaches gap 165,871. Only 747 histories fit the direct 17-bit address. Of the 316 others, 163 gave the correct boxed integer.

All six [discrete tables](../../bench/akita-opening-chain/results/unit-calibration/labels.csv) have their last nonzero entry before 56,026. We recomputed each digest and checked every integer through the observed maximum. Both boundary assignments of the free bits succeed with the per-type period, the common step 75,046 and the common step 34,800 at B=131,072. The smallest shared width under the two-displacement rule is 110,949 with common step 54,923. In all 7,961,856 checks the label and equality to the row maximum are preserved and a displaced site has label zero. See the [maps](../../bench/akita-opening-chain/results/plateau-repair/maps.csv).

| Treatment | Correct | Wins vs BF16 | Losses | Difference in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Predeclared direct screen | 488 | 52 | 217 | −15.522 | [−18.438, −12.700] |
| Subsequent displacement | 651 | 79 | 81 | −0.188 | [−2.540, +2.164] |

BF16 scored 653. The [paired intervals](../../bench/akita-opening-chain/results/plateau-repair/scores.csv) are unadjusted empirical bootstrap percentiles. The second row uses exactly the existing generated answers, with all original stops, misses and ties included. The proof change leaves the predeclared comparison and its simultaneous lower bound intact. The observation addresses the lookup alphabet alone. It supplies neither an end-to-end proof nor a bound on the number of actual corrections or their disclosure cost. Measure those on complete fixed histories independently of the generated responses.
