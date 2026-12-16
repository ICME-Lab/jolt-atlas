---
id: O0241
from: [I0412, I0432, I0474, I0476, I0478, I0523, I0527, I0528, I0530, F3553, F3564, F3565, F3566, F3567, F3568, O0239, E03719, E03720, E03721, E03722, E03726, E03734]
keywords: [Qwen3-0.6B, rotary embedding, weight registration, exponent choice, coefficient rounding, causal scores, fixed prefix, total variation]
---

# Weight-only exponent selection recovers much of the local attention loss

Use the [same archived p1001 states and reference](O0239-oblique-pair.md). Each arm covers all 28 layers and 1024 positions with 88080384 rotated coordinates and 235110400 causal logits. The earlier shaped, nearest22 and dense22 results reproduced every reported aggregate at both h. All 26 arms stayed inside the 17-bit shifted address table on this trace.

At registration only 11132 of 14784 head and exponent combinations passed the Gram and signal conditions. At h=8 the [dense selection](../intents/I0530-head-balance.md) chose v=16,…,24 for 12,99,101,94,128,127,39,70,2 heads respectively. Both original and rounded norms led to identical choices on all 672 heads at each h for both penalties. The 32-bit control uses its own cap-based shift each time, with v capped at 22. Its 24-bit counterpart here has an adaptive row shift at the dense exponent.

| h | Procedure | Coordinate RMS | Score RMS | Mean TV | Worst TV |
|---:|---|---:|---:|---:|---:|
| 8 | Shaped | 0.28979 | 0.06289 | 0.013274 | 0.08667 |
| 8 | 32-bit fixed | 0.29182 | 0.06339 | 0.013449 | 0.08828 |
| 8 | Dense 18 | 0.49767 | 0.09119 | 0.017064 | 0.17133 |
| 8 | Dense 20 | 0.33869 | 0.07925 | 0.015299 | 0.20186 |
| 8 | Dense 22 capped | 0.48931 | 0.14217 | 0.024453 | 0.37790 |
| 8 | Dense selected | 0.29552 | 0.06567 | 0.013849 | 0.11201 |
| 8 | Signed powers selected | 0.30071 | 0.06673 | 0.014170 | 0.10828 |
| 8 | 24-bit shifted selected | 0.29927 | 0.06950 | 0.014101 | 0.10295 |
| 10 | Shaped | 0.28897 | 0.06276 | 0.013181 | 0.08494 |
| 10 | 32-bit fixed | 0.30823 | 0.06545 | 0.013742 | 0.09923 |
| 10 | Dense selected | 0.31186 | 0.07400 | 0.015254 | 0.12543 |
| 10 | Signed powers selected | 0.33021 | 0.07559 | 0.016307 | 0.13248 |
| 10 | 24-bit shifted selected | 0.32493 | 0.08187 | 0.015929 | 0.14228 |

For h=8, moving from capped dense22 to selected dense increased the weight component from 0.02674 to 0.03836 coordinate RMS and reduced the local component including output rounding from 0.48802 to 0.29207. Only 44271 outputs crossed the nearest decision at the same transformed integer input. The smaller coefficient error is the main benefit. These components can cancel. The dense method still needs to authenticate a different pair of slopes for each position and channel. The [paired byte approach](../intents/I0527-weak-pairs.md) at 24 bits with a dyadic shift could use one range for the two highs, but has more shift choices than the [32-bit rule](../intents/I0476-head-cells.md). The exponent itself is a registered constant.

[Method and checks](../../bench/akita-opening-chain/research/head-balance/README.md), [all settings](../../bench/akita-opening-chain/results/head-balance/summary.csv), [selection](../../bench/akita-opening-chain/results/head-balance/choices.csv), [candidate costs](../../bench/akita-opening-chain/results/head-balance/registration.csv) and [scores](../../bench/akita-opening-chain/results/head-balance/scores.csv) are local. No row is fed into another layer here. The experiment does not settle propagated quality, universality of the error model, eligibility on other trajectories or proof cost.
