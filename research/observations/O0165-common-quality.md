---
id: O0165
from: [I0432, I0435, I0436, I0439, O0154, O0162, O0163, E03058, E03063, E03064, E03066, E03070, E03071]
keywords: [common mass, BF16, Qwen3-0.6B, attention, fused projection, fixed point, teacher forcing, output rounding, WikiText]
---

# Fixed mass permits one final rounding on the held-out attention trajectories

Change the [integer probability and output rule](../intents/I0435-common-mass.md) in [g26](O0154-grid-transfer.md) and score the last 128 tokens of each of 24 reset WikiText windows. The [seven trajectories](../../bench/akita-opening-chain/research/common-quality/README.md) share one reference BF16 stream. KL is forward from BF16. A top change counts disagreement with its choice. Correct compares to the observed continuation. All but the final row retain all keys. The separate control rounds both before and after the output matrix.

| log₂ R | K | Rounding and history | Correct of 3072 | Top changes | KL | NLL | Mean anchor ppm |
|---:|---:|---|---:|---:|---:|---:|---:|
| 20 | 1 | Final | 1299 | 134 | 0.003833 | 3.07918 | 261.02 |
| 20 | 1 | Separate | 1306 | 144 | 0.003777 | 3.07919 | 261.01 |
| 20 | 4 | Final | 1299 | 135 | 0.003876 | 3.07717 | 64.46 |
| 24 | 4 | Final | 1300 | 136 | 0.003847 | 3.08033 | 65.27 |
| 28 | 1 | Final | 1301 | 132 | 0.003899 | 3.08233 | 261.52 |
| 28 | 16 | Final | 1310 | 135 | 0.003794 | 3.07856 | 16.33 |
| 20 | 1 | Final, 128 short groups | 1302 | 577 | 0.162931 | 3.11559 | 261.22 |

All six full-history rules preserve the 1703 high-margin choices. Under the [short mask](O0163-sink-quality.md), 77 change. [Paired bootstrap](../../bench/akita-opening-chain/results/common-quality/paired.csv) gives the primary R=2²⁰, K=1 rule a KL change of −0.000022 [−0.000204,0.000141] and an NLL change of −0.001295 [−0.003845,0.001359] vs full g26. Separate rounding changes the latter by +0.000011 [−0.002417,0.002155] vs final-only. K=16 at R=2²⁸ has a smaller theoretical row error and gains 11 correct over the primary candidate, with little resolution on mean KL. These exploratory comparisons reuse the panel. They establish neither a generation tolerance nor a speed advantage.

## Bounds and replay

Across [4704 layer and window records](../../bench/akita-opening-chain/results/common-quality/layers.csv), all covered masses meet the two threshold comparisons and the corrected row sums are exact. The largest visible shifted address is 124363. Both 28-bit rules exceed the early 2⁶² public envelope in nine windows each, all at layer index 26. All satisfy [the wider condition](../intents/I0439-wide-envelope.md). For K=1 the largest correction is 590 with 20 bits and 140410 with 28. Increasing precision can change the range proof even when the address width is unchanged.

Use the [archived hashes](../../bench/akita-opening-chain/results/common-quality/fixtures.csv) to compare the proof treatments on the primary rule and its masked analogue, including the same output weights and public integer table. The public certified bounds for those fixtures are separate checks. See the [measured maxima](../../bench/akita-opening-chain/results/common-quality/summary.csv) and [per-window hashes](../../bench/akita-opening-chain/results/common-quality/test.csv).
