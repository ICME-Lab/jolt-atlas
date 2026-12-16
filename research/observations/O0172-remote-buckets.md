---
id: O0172
from: [I0432, I0433, I0445, O0163, O0170, F3035, F3036, F3038, E03150, E03151, E03169, E03171, E03174, E03175]
keywords: [Qwen3-0.6B, GQA, public tokens, distant attention, equal budget, causal attention, key pooling, recency, KL divergence]
---

# Does grouping old values outperform keeping more recent keys?

On the [fixed Qwen3-0.6B panel](O0170-swiglu-quality.md), grouping by public token ID retained a substantially better next-token distribution than discarding the remote positions at unchanged recent width. Giving a recency control exactly the same number of active scores at each query removed evidence of an advantage.

## Complete trajectories

The [experiment](../../bench/akita-opening-chain/research/remote-buckets/README.md) evaluated 64 fixed requests, 22,956 input positions and 17,375 response targets. All candidates started from g26 and recomputed the entire trajectory. Apply the [fixed mask](O0163-sink-quality.md) to 128 physical groups with two query heads each, across 28 layers. Leave 192 other query heads full. Keep the initial 32 positions and W recent positions, counting the current one. For a group of older positions use the last old key, its multiplicity and the sum of all values. “Echo” gives the old value to the latest non-sink recent copy instead and drops the contribution if absent. The two fixed 32-bucket hashes take the remainder of token ID or position modulo 32.

| Policy | W | Most local slots | All active scores, millions | KL from BF16 | NLL | BF16 top choice changes at margin ≥1 |
|---|---:|---:|---:|---:|---:|---:|
| Full g26 | all | 626 | 2003.28 | 0.001409 | 0.15636 | 0 |
| Drop | 96 | 128 | 1477.60 | 0.026852 | 0.18655 | 132 |
| Drop | 64 | 96 | 1348.00 | 0.054443 | 0.21816 | 288 |
| Echo | 96 | 128 | 1477.60 | 0.286031 | 0.45394 | 1317 |
| Token | 96 | 271 | 1733.06 | 0.008446 | 0.16452 | 31 |
| Token | 64 | 239 | 1652.85 | 0.013203 | 0.17130 | 48 |
| Token hash | 64 | 128 | 1460.14 | 0.047691 | 0.21129 | 244 |
| Position hash | 64 | 128 | 1477.60 | 0.063869 | 0.22873 | 327 |

KL and NLL are means in nats per target. Counts include the full heads. None exceeded the 17-bit score-gap alphabet. See [rows](../../bench/akita-opening-chain/results/remote-buckets/items.csv), [totals](../../bench/akita-opening-chain/results/remote-buckets/summary.csv) and [paired differences](../../bench/akita-opening-chain/results/remote-buckets/paired.csv).

## Equal counts

The control uses W plus the number of distinct older IDs for its recent width. Its left boundary moves by zero or one. It needs only the prefix and never groups values. The [matched runs](../../bench/akita-opening-chain/results/remote-buckets/same-slots-items.csv) checked equality of active counts per query and disjoint assignment of recent keys to successive live slots. The [paired results](../../bench/akita-opening-chain/results/remote-buckets/same-slots.csv) use 30,000 bootstrap resamples of whole requests, preserving the paired methods and recomputing target-weighted means. These are pointwise descriptive intervals on a development set.

| W | Recent KL | Token minus recent KL, 95% interval | NLL difference | Change in target hits, pp |
|---|---:|---:|---:|---:|
| 96 | 0.008902 | −0.000456 [−0.001642, +0.000712] | −0.000187 | −0.052 |
| 64 | 0.013103 | +0.000100 [−0.001685, +0.001945] | +0.001756 | −0.132 |

## Limits and diagnosis

On each final input row only, keep the full g26 states and compare unrounded head outputs under the candidate weights. Include the adjustment to the diagonal. The [error split](../Akita/RemoteBuckets.lean) gives pooled within-group, mass-shift and total norms divided by the full read norm of 0.0434, 0.0494 and 0.0663 for Token at W=96. For Echo these are 0.4475, 0.5243 and 0.7191. The components need not be orthogonal. The expanded-column simulator agreed with the remote interval transpose on the sampled signed integer probes. It did not measure a sparse kernel, group padding, a proof, wall time or generated-answer quality. A variable number of distinct IDs can grow linearly in context length. Revisit a grouping rule if it improves the matched control while also shrinking the proof domain.
