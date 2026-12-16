---
id: O0163
from: [I0432, I0433, I0434, O0154, O0161, E03018, E03039, E03041, E03043, E03045, E03047, E03055, E03056]
keywords: [Qwen3-0.6B, sink attention, retrieval heads, calibration, WikiText, BF16, GSM8K, paired answers, direct gaps]
---

# A fixed attention mask separates top prediction, loss and generated answers

Apply the [frozen visibility rules](../../bench/akita-opening-chain/research/sink-quality/README.md) to g26. A selected physical group shortens two query heads. Width 128 keeps the first 32 positions and the latest 96. Width 64 keeps 16 and 48. All other groups keep the full history. Ranking on a separate validation split uses the change of the unprojected heads, choosing the smallest first. Of the primary 128 groups, 99 are in layers 0–13 and 29 in layers 14–27, including every group in the first nine layers.

## Teacher-forced comparisons

Use the same [24 WikiText windows](O0154-grid-transfer.md), scoring the final 128 predictions of each. The full control reproduces the 24 g26 prediction hashes. Forward KL takes the original BF16 stream as reference. The fourth column counts changes among the 1703 reference predictions with top-two log probability margin at least one.

| Width | Short groups | KL | Strong flips | NLL | Correct of 3072 | Billion pairs |
|---:|---:|---:|---:|---:|---:|---:|
| Full | 0 | 0.00386 | 0 | 3.0805 | 1297 | 9.871 |
| 128 | 64 | 0.03341 | 11 | 3.0832 | 1312 | 7.496 |
| 128 | 96 | 0.06670 | 28 | 3.0813 | 1307 | 6.308 |
| 128 | 128 | 0.16278 | 75 | 3.1141 | 1303 | 5.120 |
| 128 | 160 | 0.23991 | 115 | 3.1670 | 1281 | 3.932 |
| 64 | 96 | 0.16554 | 92 | 3.1424 | 1292 | 5.984 |
| 64 | 128 | 0.29012 | 150 | 3.1890 | 1274 | 4.688 |
| 128 | 128 shuffled | 0.27721 | 163 | 3.2438 | 1212 | 5.120 |

At 128 selected groups and width 128, the [paired NLL increase](../../bench/akita-opening-chain/results/sink-quality/paired.csv) is 0.03364 [0.00805,0.05816] and the difference in correct predictions per 128 is 0.25 [−0.75,1.20833] vs full. Selection recovers 91 correct predictions against the one equal-cost shuffle. Halving the width again saves only 8.44% more pairs at this count and doubles the strong flips. The [maximum address](../../bench/akita-opening-chain/results/sink-quality/summary.csv) across all eight runs is 124011. The full and mixed [1024-position fixtures](../../bench/akita-opening-chain/results/sink-quality/fixtures.csv) reach 106902 and 89580 respectively.

## Generated answers

Freeze 128 groups and width 128 before evaluation. Repeat [O0161](O0161-unit-reasoning.md) with the same settings and noise. The [primary judge](../../bench/akita-opening-chain/results/sink-quality/quality.csv) credits 137 of 256 vs BF16's 159. Ten gains and 32 losses give −8.59375 pp [−13.671875,−3.90625]. Against full g26 there are 11 gains and 32 losses, −8.203125 pp [−13.28125,−3.515625]. The secondary last-number grade credits 139 vs 161 BF16. The observed losses exceed all three illustrative tolerances. The interval lies below the 1 and 3 pp margins and overlaps the 5 pp margin.

There are 238 stops, 227 parseable boxes, 36 paths with a repeated block of 16 tokens, five exact matches with the first reference stream and 68649 generated tokens. The largest [live gap](../../bench/akita-opening-chain/results/sink-quality/generation-gaps.csv) is 109013. The 5963983040 live pairs give 43.53 million per correct answer. The [per-success ratios](../../bench/akita-opening-chain/results/sink-quality/work.csv) vs full g26 are 0.839 [0.759,0.930] for live pairs, 1.144 [1.045,1.258] for occupied input positions and 1.025 [0.908,1.161] for one enclosing padded tree. The separate padded rectangles ratio is 0.860 [0.757,0.979]. In particular the first two metrics favor opposite procedures. None is a time measurement.

This small selected panel uses only one seed and one non-thinking task. A full-history proof optimization avoids changing the model. Retaining the entire prompt in a shortened model is another untested option. The data do not identify which excluded keys caused answer failures.
