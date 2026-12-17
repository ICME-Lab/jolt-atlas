---
id: O0278
from: [I0001, I0432, I0521, I0523, I0543, I0559, I0575, I0576, F3860, F3861, F3862, F3867, O0248, O0258, O0261, O0276, O0277, E04053, E04054, E04055, E04059, E04065]
keywords: [Qwen3-0.6B, single weight, clipping, quantization, integer inference, teacher forcing, prediction margin, KL divergence, ablation, fixed response]
---

# One clipped attention coefficient changed 100 of 17375 top choices

In [once24](../intents/I0543-short-prefix.md) use the Q12 O matrix in layer 5 of the pinned Qwen3-0.6B. The BF16 coefficient at [13,700] is exactly −0.59375, or −2432 units of 1/4096. Signed twelve-bit integers at that scale cover [−0.5,0.499755859375]. A [changed integer origin](O0277-axis-offsets.md) or a fixed correction can preserve every logical coefficient. Here intentionally replace this one coefficient. Use −2048 for clipping, −384 to omit a proposed 2048-unit point adjustment, or zero to remove it.

## Compare the same supplied histories

Use [the full readout workload](O0261-connected-claim.md). On 64 prompts and responses, all 22956 input positions and 17375 targets are included. Replay all layers and prefill with the supplied tokens, including after a mismatch. Match the [original integer replay](O0248-level-history.md), all 57 stage decisions per position against the native control and all unchanged policy digests. For each substitution check that immediately after the O projection only channel 13 changes by exactly the integer increment times the same unrounded V mixture at 700. Use unit-temperature softmax for losses and KL in nats. Policy uses the previous temperature 0.7, top 20, mass 0.8 and the identical seed and positions.

| Q12 integer | Changed leaders | Leaders matching target | Mean target loss | KL from once24 | KL from BF16 | Changed policy choices | Policy misses |
|---:|---:|---:|---:|---:|---:|---:|---:|
| −2432 | 0 | 16534 | 0.155630 | 0 | 0.001324 | 0 | 162 |
| −2048 | 100 | 16531 | 0.156030 | 0.000482 | 0.001347 | 94 | 177 |
| −384 | 114 | 16523 | 0.155389 | 0.000491 | 0.001314 | 107 | 167 |
| 0 | 104 | 16519 | 0.155719 | 0.000504 | 0.001314 | 105 | 175 |

In the [primary contrast](../../bench/akita-opening-chain/results/one-weight/paired.csv) the change in top-choice agreement was −0.0173 percentage points, with 44 gains and 47 losses. The exploratory 95% whole-history resampling interval was [−0.0998,+0.0606] points. Average target loss rose 0.000400 nats [0.000069,0.000732]. Mean total variation between the two probability vectors was 0.005374, median 0.000202 and maximum 0.175434. The leaders never changed at the 15233 sites with original logit gap at least one, even on ablation. Loss did not order the three substitutions by their magnitude.

## Where the difference appeared

On clipping, the mean absolute change to one channel directly after layer 5 attention was 0.004051 in real model units, with maximum 0.042482. The immediate divisor changed at 11894 positions. At least one component of the next normalized row changed at 19047 positions. By the last direction every input row differed in some component. The full seeded policy vector remained identical to the original integer one on 15 histories, and 7 matched every supplied target compared to 3 initially. These are different tests.

The [aggregate](../../bench/akita-opening-chain/results/one-weight/panel.csv) and [history rows](../../bench/akita-opening-chain/results/one-weight/fixed.csv) describe a reused panel with many common prefixes. The response targets are the supplied tokens. Neither the small change in average loss nor the number of changed decisions establishes accuracy of free-running task answers. The [driver](../../bench/akita-opening-chain/research/one-weight/README.md) uses a distinct evaluation for that question. There is no inference proof timing result here.
