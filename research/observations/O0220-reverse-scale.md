---
id: O0220
from: [I0147, I0161, I0432, I0471, I0478, I0501, I0508, I0509, F3224, F3225, F3226, F3429, F3430, F3431, F3432, F3433, F3434, F3435, O0188, O0211, O0219, E03586, E03587, E03588, E03592, E03594]
keywords: [normalization, Qwen3-0.6B, reverse scale, precision schedule, common range, mixed slopes, interval cost]
---

# Mixed slopes need public choices on 450 out of 482334 original rows

Replay [four changes to the integer normalizer](../intents/I0509-reverse-scale.md) on the 57 fixed states of each [previous Q10 test](O0188-small-norm.md), including p1001. Use u=32, original gains, all 493910016 sites. The [summary](../../bench/akita-opening-chain/results/reverse-scale/summary.csv) includes p1001 exactly once in all. Count bytes for a fixed-length interval index at every affected site, using the same 16-bit table for each key. The verifier factor count measures terms in a public row contraction at the final point. Column terms are counted separately.

| Rule | Max q | Rows with q>B | Forced shifts | Bytes | Row terms | Column terms | RMS | Peak row norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reverse | 263084 | 481965 | 15595928 | 61776000 | 482334 | 583680 | 0.288979 | 10.95732 |
| Nonadjacent | 438474 | 561 | 468570 | 213248 | 5940324 | 1967580 | 0.293559 | 21.69935 |
| Dense | 87759 | 450 | 85946 | 57600 | 96940672 | 583680 | 0.290773 | 47.93982 |
| Mixed | 87759 | 450 | 85946 | 57600 | 6046056 | 2489820 | 0.294182 | 47.93982 |

All four pass the measured Y high limit. Peak absolute errors in integer output units were 3.968, 19.557, 46.946 and 46.946 respectively. At p1001 the mixed rule has 50 affected rows, 12588 forced sites, 6400 index bytes, 728460 row and 248982 column terms. Dense costs 11730944 row and 58368 column terms for the same index bytes. Reverse uses 58368 of each term with 7474432 index bytes. Its forced fraction leaves room for compression at a verifier cost.

In a separate [five-stage test](../../bench/akita-opening-chain/results/reverse-scale/steps.csv) on p1001 with u=16, the largest q is 526125. The mixed rule uses 640 bytes in all and the peak row norm is 35.344. The [driver](../../bench/akita-opening-chain/research/reverse-scale/README.md) checks exact quotient reconstruction, the pre-rounding budget, the signed cap and the energy. Counts omit the commitment, response, other public fields and authentication of the verified rows and their powers. No replacement feeds the next position or stage. The figures establish neither task quality nor a reduction in total proof time.
