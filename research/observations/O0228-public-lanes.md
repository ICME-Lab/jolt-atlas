---
id: O0228
from: [I0432, I0435, I0436, I0438, I0445, I0506, F3415, F3416, F3417, F3418, F3419, F3420, O0163, O0168, O0172, O0213, O0224, E03570, E03637]
keywords: [Qwen3-0.6B, public replacement, attention window, prompt retention, forward KL, recency, common mass]
---

# Retaining the whole prompt did not reliably improve KL at a matched number of scores

Use [the public replacement rule](../intents/I0506-public-lanes.md) at two widths on complete supplied histories. Keep 96 physical KV groups fully visible and apply the same policy on 128 other groups in all 28 layers combined. Use common-mass r20 throughout and check the original prediction digests. The 64 requests have 22956 input positions and 17375 fixed targets. KL runs from BF16 to the integer prediction. NLL is the mean negative log probability of the supplied target, also in nats.

The [prespecified contrast](../events.md#L3570) for prompt priority minus recency at prompt length plus 64 gives +0.000816 KL with [−0.002195,+0.003742] from a 95 percent paired percentile bootstrap of whole requests with target counts retained. The corresponding change with 96 extra places is −0.001306 [−0.003652,+0.000932]. Neither interval settles the sign. The second width and all other comparisons are exploratory.

| Rule | Active scores | Trees | KL | NLL | BF16 top changes | Of which gap ≥1 | Target matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 2003281728 | 1031 | 0.001410 | 0.155977 | 176 | 0 | 16525 |
| 32 + 96 | 1477602368 | 788 | 0.026796 | 0.186098 | 611 | 133 | 16303 |
| Recent 64 | 1581887552 | 838 | 0.015150 | 0.172078 | 418 | 65 | 16418 |
| Prompt 64 | 1581887552 | 838 | 0.015966 | 0.171846 | 452 | 76 | 16416 |
| Digit 64 | 1581887552 | 838 | 0.016252 | 0.174082 | 421 | 71 | 16397 |
| Input digit 64 | 1581887552 | 838 | 0.015162 | 0.172624 | 416 | 62 | 16428 |
| Recent 96 | 1682018368 | 878 | 0.010503 | 0.165917 | 350 | 46 | 16454 |
| Prompt 96 | 1682018368 | 878 | 0.009198 | 0.164580 | 373 | 49 | 16457 |
| Digit 96 | 1682018368 | 878 | 0.010795 | 0.166712 | 367 | 48 | 16450 |
| Input digit 96 | 1682018368 | 878 | 0.010452 | 0.166078 | 350 | 44 | 16454 |

Every plan kept the shifted address below 131072. Paired strip message estimates for full, fixed window, prompt plus 64 and prompt plus 96 total 8528448, 6455600, 6883216 and 7233392 bytes across the panel. Other proofs, openings, policy execution, mask setup and table costs are excluded.

See [reproduction](../../bench/akita-opening-chain/research/public-lanes/README.md), [request rows](../../bench/akita-opening-chain/results/public-lanes/items.csv), [paired changes](../../bench/akita-opening-chain/results/public-lanes/paired.csv) and [summaries](../../bench/akita-opening-chain/results/public-lanes/summary.csv). A layout count cannot establish a time ratio. No generation score was measured for the changed policies.
