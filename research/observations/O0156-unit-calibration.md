---
id: O0156
from: [I0001, I0406, I0419, I0425, I0426, I0427, F2885, F2903, F2913, O0149, O0151, O0153, O0154, E02972, E02989, E02990]
keywords: [Qwen3-0.6B, BF16, attention gap, GQA, score calibration, exponential units, Akita, exception list]
---

# Calibrating the gain before integer rounding removes most large gaps at similar average KL

Choose at most six fixed scales by [validation peaks](../../bench/akita-opening-chain/results/unit-calibration/calibration.csv) at γ=2. Share the scale across either an entire layer or the two query heads and one key head of each KV group. This is a static change to the integer function. Each paired gain starts from the BF16 checkpoint. The [score table](../intents/I0426-unit-columns.md) compensates for the chosen unit. Keep the exact displacement rule for gaps above the trial alphabet.

Use the same 24 WikiText-2 raw test windows as [O0154](O0154-grid-transfer.md), 3072 prediction positions and 9871425536 live pairs. Count a displacement at raw gap ≥ 2^b. The last column counts changes of the BF16 top token. All arms agree with BF16 at the 1703 positions with a top-two margin of at least one.

| Scale | b | Phase bits | n=16γ | Maximum gap | Displacements | Mean KL | Changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| γ=2 | 17 | 8 | 32 | 185236 | 21879 | 0.003063 | 118 |
| Layer | 16 | 8 | 18–25 | 70459 | 25 | 0.004160 | 145 |
| KV group | 16 | 8 | 18–28 | 72833 | 57 | 0.004347 | 138 |
| Layer | 17 | 8 | 26–36 | 142245 | 26 | 0.003053 | 130 |
| KV group | 17 | 8 | 26–41 | 152006 | 97 | 0.002958 | 127 |
| KV group | 17 | 10 | 26–41 | 150273 | 90 | 0.002933 | 120 |

With a 17-bit alphabet the group program selects n in {26,30,33,36,38,41}. Relative to γ=2 with Q8 phases the change in mean KL is −0.0001050 [−0.000217,0.000011] with Q8 phases and −0.0001296 [−0.0002650,−0.0000048] with Q10 phases. The Q10 minus Q8 phase comparison itself gives −0.0000247 [−0.0001463,0.0001050]. These are [paired descriptive intervals](../../bench/akita-opening-chain/results/unit-calibration/paired.csv) on familiar text. Top-token changes do not order the arms in the same way. The lack of a large gap on a validation prefix gives no universal bound.

See the [method](../../bench/akita-opening-chain/research/unit-calibration/README.md), [gains and score summary](../../bench/akita-opening-chain/results/unit-calibration/summary.csv) and [fixed-unit control](../../bench/akita-opening-chain/results/grid-transfer/summary.csv). The number of displaced cells is only one part of Akita cost. Aggregation, coefficient access, division, phase storage, row proofs and the original attention occurrences also require work. A change in free-generation accuracy cannot be inferred from these windows.
