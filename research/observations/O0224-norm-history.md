---
id: O0224
from: [I0432, I0435, I0470, I0471, I0478, I0492, I0500, I0501, O0188, O0211, O0213, E03544, E03545, E03597, E03611, E03623, E03625]
keywords: [Qwen3-0.6B, RMSNorm, propagated logits, energy switch, canonical split, common mass, fixed predictions, integer gain]
---

# Fewer than 0.25 percent of rows took the high correction on each of three attention paths

Replay the [64 fixed BF16 histories](../../bench/akita-opening-chain/research/norm-history/README.md) under eight normalization rules for each of Q10, g26 and r20. Use all 22956 input positions at the 57 hidden and final normalizations. Score all 17375 supplied targets through the final one. The reference has 16517 target matches and 15352 positions with a logit gap of at least one. The comparison changes the normalizer throughout a trajectory. All later inputs are recomputed.

| Attention | Rule | Corrected rows | Nonzero offsets | BF16 top changes | At gap ≥1 | Target matches | NLL minus BF16 |
|---|---|---:|---:|---:|---:|---:|---:|
| Q10 | Old | 0 | 0 | 487 | 32 | 16434 | 0.018621 |
| Q10 | Dense switch | 3200 | 57344 | 476 | 33 | 16445 | 0.018737 |
| Q10 | Nonadjacent switch | 3264 | 76544 | 501 | 36 | 16412 | 0.018863 |
| g26 | Old | 0 | 0 | 169 | 0 | 16531 | 0.001321 |
| g26 | Dense switch | 3200 | 56704 | 184 | 0 | 16526 | 0.000849 |
| g26 | Nonadjacent switch | 3264 | 75584 | 182 | 0 | 16541 | 0.001036 |
| r20 | Old | 0 | 0 | 176 | 0 | 16525 | 0.000942 |
| r20 | Dense switch | 3200 | 56704 | 189 | 0 | 16539 | 0.000945 |
| r20 | Nonadjacent switch | 3264 | 75584 | 203 | 0 | 16527 | 0.001284 |

Each run covers 1308492 rows. On r20, always correcting needs 3300267 and 3299708 offsets respectively. Omitting all corrections in those two rules exceeds the local Euclidean error limit of 64 on 64 and 320 rows. The old r20 control exceeds it on 623. Neither [energy switch](../intents/I0501-norm-history.md) exceeds it. Across all 24 combinations the largest absolute X high, Y high and consecutive X high change are 127, 8 and 127. The maximum direct address in g26 and r20 is 100344. The Q10 gap has different units.

The r20 dense switch changes NLL relative to old by +0.000003 nats per target. A pointwise 95 percent paired bootstrap over complete histories gives [−0.000332,+0.000344]. For the nonadjacent switch the corresponding change is +0.000343 with [−0.000033,+0.000713]. Its BF16 disagreement rate increases by 0.155 percentage points with [+0.040,+0.267]. The comparisons are exploratory.

See the [complete summary](../../bench/akita-opening-chain/results/norm-history/summary.csv), [request results](../../bench/akita-opening-chain/results/norm-history/items.csv) and [paired contrasts](../../bench/akita-opening-chain/results/norm-history/paired.csv). These scores neither certify generation nor extend the [independent task screen](O0213-quality-confirm.md) to changed rules. A smaller offset count still requires authentication, canonical splits on selected rows and a measured proof.
