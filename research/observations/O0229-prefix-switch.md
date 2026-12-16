---
id: O0229
from: [I0432, I0435, I0501, I0505, I0515, F3465, F3466, F3467, F3468, F3469, O0224, O0226, E03265, E03623, E03626, E03629, E03630, E03638]
keywords: [Qwen3-0.6B, first position, constant prefix, switch correction, complete history, RMSNorm, propagation]
---

# The isolated first token accounts for all six switch correction totals

The 64 [complete requests](O0224-norm-history.md) start with token 151644 followed by a different ID. Recompute that token alone under each of the 24 family and rule combinations. For the shortest complete request, item 525, compare the first-position X and Y vectors at all 57 stages directly with this one-token control. Check the full request prediction digest and integer counters. In separate runs test four repetitions of the first ID and the first two positions of the wiki23 prefix 284,284,76325. All compared initial vectors agree exactly. The counts in the fourfold run are four times the one-token counts for additive metrics.

| Family | Rule | Corrected rows on one first token | Offsets on one first token | Remaining rows corrected over 64 | Remaining offsets over 64 |
|---|---|---:|---:|---:|---:|
| Q10 | Dense switch | 50 | 896 | 0 | 0 |
| Q10 | Nonadjacent switch | 51 | 1196 | 0 | 0 |
| g26 | Dense switch | 50 | 886 | 0 | 0 |
| g26 | Nonadjacent switch | 51 | 1181 | 0 | 0 |
| r20 | Dense switch | 50 | 886 | 0 | 0 |
| r20 | Nonadjacent switch | 51 | 1181 | 0 | 0 |

For all 64, remaining counts are obtained by subtracting the one-token counts from each saved complete counter. Each is nonnegative. This attribution uses deterministic prefix consistency. Only item 525 had the raw first row compared directly in this replay. A different pattern appears under old r20. Its one-token row errors exceed 64 in eight stages, leaving 111 more excesses beyond the first input over the 64 requests.

The [driver](../../bench/akita-opening-chain/research/prefix-energy/README.md) and [measurements](../../bench/akita-opening-chain/results/prefix-energy/norm-history.csv) test the stored arithmetic. The [prefix theorem](../intents/I0515-prefix-energy.md) requires the stated mean and update hypotheses. The experiment does not measure a prefix proof or guarantee that a later correction cannot occur.
