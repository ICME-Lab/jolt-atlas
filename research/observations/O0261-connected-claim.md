---
id: O0261
from: [I0001, I0432, I0543, I0559, I0560, F3770, F3773, F3774, F3775, O0248, O0258, E03928, E03930, E03932, E03935, E03941]
keywords: [Qwen3-0.6B, top K, nucleus sampling, policy replay, fixed history, inference acceptance, ceiling, ordered prefix]
---

# A mean of 1.56 exposed leaders determines the replayed choice

Re-evaluate [once24](O0258-short-prefix.md) on all [64 fixed histories](../../bench/akita-opening-chain/results/answer-proof/fixed.csv). Include the first response prediction and final stop for each request. The [replay](../../bench/akita-opening-chain/research/connected-claim/readout.py) repeated all direction digests and compared every rounded vocabulary score with its integer projection at shift 20. All 2,639,888,000 rounded integers matched. Every selected list agreed with descending score and increasing ID, including 66 positions tied at the rank-20 boundary. This reuses the original dot kernel. The raw comparison checks the rounding path.

Of 17,375 targets, 841 disagreed with the first maximum, zero lay outside the twenty, 30 lay outside the nucleus and 162 differed under the actual sampled choice. At every request the [independent generation](O0258-short-prefix.md) agreed on the prefix up to and including the first differing prediction, or through the entire response in the three exact cases. Subsequent decisions on the supplied history are still in the totals. The 61 other requests fail the full reproduction test. These observations neither reject the quality evidence nor certify an alternative response as the original.

Use the [proposed limits](../intents/I0560-policy-prefix.md) with 20 slots, temperature 0.7, threshold 0.8, seed 2979 and the original token-indexed noise. Count each revealed ID and its Q10 score as one entry. The evaluator uses binary64 and retains the same length and operation order for the two sums at the bounds. If the pivot is beyond m, the prefix fails unless the twenty-entry fallback is used.

| Requirement | Ceiling | Entries | One entry | Largest list |
|---|---|---:|---:|---:|
| Full list | Rank only | 347500 | 0 | 20 |
| Exact pivot | Rank only | 46456 | 0 | 20 |
| Decision | Rank only | 44264 | 0 | 15 |
| Exact pivot | Derived | 29164 | 11957 | 20 |
| Decision | Derived | 27149 | 11957 | 14 |

Only 20,373 entries belong to the true nuclei. This oracle sum would presume knowledge of the pivot. For decision with the derived cap, 4,156 positions still allow multiple pivot counts. At 17,115 positions the shortest certificate imposes a tighter upper bound than the last revealed score. No reduction in outsider verification work follows from disclosing fewer scores. The [per-request results](../../bench/akita-opening-chain/results/connected-claim/items.csv), [prefix lengths](../../bench/akita-opening-chain/results/connected-claim/prefix.csv), [totals](../../bench/akita-opening-chain/results/connected-claim/summary.csv) and [method](../../bench/akita-opening-chain/research/connected-claim/README.md) describe an exposed control, without an Akita timing claim, private sampling or a guarantee across math libraries.
