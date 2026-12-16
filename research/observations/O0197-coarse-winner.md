---
id: O0197
from: [I0085, I0133, I0204, I0305, I0485, F3301, F3302, F3303, F3304, F3305, O0059, O0121, E03444, E03446]
keywords: [Q10, coarse input, vocabulary gap, first maximum, signed displacement, rounding, full sequence]
---

# A single unsigned word covers almost all comparisons at individually chosen scales

Use the [archived Q10 states](../../bench/akita-opening-chain/research/coarse-winner/README.md) and [complete scan](../../bench/akita-opening-chain/results/coarse-winner/summary.csv). The smallest-ID winners of the rounded and unrounded integer products match each other and all 1001 supplied predictions at 117 distinct IDs. This agreement is specific to these states. There are 152087936 pairs including 1001 winners. Of these the ordinary rounded gaps reach 2²⁴ on 150496817 pairs, with maximum 67223533. The relaxed [29-bit example](O0121-head-images.md) remains valid.

Use W from the tied head and s from a fixed grid of nine scales. Choose u by rounding y/s. Use the least integer e with ‖y−su‖≤se and Rᵢ=ceil‖Wᵢ‖. Test the [coarse gap](../intents/I0485-coarse-winner.md). Negative values require a comparison at the actual y. High values can take a positive displacement. Exclude winners from all the following counts, as their exact products are required in every arm.

| Decision and scale | Negative | High | Negative outside 132 seen rows | High outside | Distinct unseen IDs in both tails combined |
|---|---:|---:|---:|---:|---:|
| Rounded 768 | 22500 | 2850 | 21015 | 2847 | 7886 |
| Rounded 896 | 44763 | 0 | 42569 | 0 | 11748 |
| Rounded fewest | 5650 | 388 | 4854 | 388 | 2608 |
| Rounded fewest outside | 5686 | 353 | 4873 | 353 | 2589 |
| Integer fewest | 5638 | 400 | 4842 | 400 | 2616 |

The [per-position choices](../../bench/akita-opening-chain/results/coarse-winner/positions.csv) minimize the indicated total over the full scan, breaking ties by smaller s. On the rounded fewest arm the largest |u| is 259, the largest e is 10, and 266 positions have an unseen tail. A single positive displacement of 65536 suffices for every high. The 4854 unseen low edges involve 2308 distinct IDs. Checking the seen rows for free would require their authenticated scores at these positions. Reusing an embedding authenticates only the row itself.

This is an oracle calculation with both the full direct matrix and nine coarse scans. A prover needs only a valid choice, including one fixed s. At one test for each coarse comparison and input coordinate and two for each exact negative nonwinner this gives 153124260 tests on the rounded fewest arm, before the supplied winning scores, small scalar checks, counts or any padding. Two per exact comparison gives 304175872. The older [cover](O0059-compact-cover.md) reduced the count of pairs, priced different digits, and retained the original choice. Neither the comparison count nor a source-bit total establishes an Akita speed ratio.
