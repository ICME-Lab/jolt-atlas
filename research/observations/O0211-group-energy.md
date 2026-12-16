---
id: O0211
from: [I0147, I0161, I0471, I0491, I0492, I0500, F3337, F3382, F3383, F3384, F3385, F3386, F3387, F3388, O0188, O0203, O0204, E03539, E03540, E03541, E03542, E03543]
keywords: [group energy, canonical signed word, greedy dyadic partition, contiguous intervals, Q10, normalization, loose filter, fallback]
---

# Group coverage on 493,910,016 signed state entries

Replay the same ten Q10 histories and all 57 stages per history as in the [energy study](O0204-low-energy.md). Use the [saved filter trials](../../bench/akita-opening-chain/results/short-rectangle/coefficients.csv), including their failures. At lengths 2048 and 384 the X filter passed on 568 of 570 planes. For one plane each in wiki01 and wiki07 count 1,048,576 direct tests. With these fallbacks the centered rule requires 29,406,632 occurrences on dyadic groups or 20,585,563 with optimal contiguous grouping. This is the cost of enforcing the split given the preliminary lift.

| Quantity for p1001 | Dyadic | Contiguous |
| --- | ---: | ---: |
| Old low entries | 59,768,832 | 59,768,832 |
| Whole rows covered at once | 21,579 | 21,579 |
| Group sums and additional early words | 1,446,738 | 953,764 |
| Direct entries | 359,876 | 295,733 |
| Centered checks | 3,253,352 | 2,203,261 |
| Square-only checks | 3,253,370 | 2,203,270 |
| Centered partition bytes | 376,888 | 1,348,400 |
| With one more residual per entry | 63,022,184 | 61,972,093 |

The 2048 by 384 X filter for p1001 costs another 2,323,513,344 signed terms and 554,268 bytes in these formats. The smaller 512 by 384 case accepted only 43 planes, leading to 15,198,074 centered dyadic low checks. The full [counts](../../bench/akita-opening-chain/results/group-energy/summary.csv) include the failed attempts in filter terms. The [per-stage data](../../bench/akita-opening-chain/results/group-energy/steps.csv) precede filter selection.

These are representation costs on recorded X. The final row of the table adds a hypothetical one-word Y residual to the centered counts. Replacing normalization in inference changes subsequent X and may change the directory. No speed ratio, prover peak, proof size, noninteractive security or task quality follows from these occurrence counts.
