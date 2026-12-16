---
id: O0226
from: [I0147, I0168, I0435, I0501, I0505, I0509, I0513, I0515, F3389, F3410, F3414, F3465, F3466, F3467, F3468, F3469, O0204, O0217, O0220, O0223, O0224, E03265, E03626, E03628, E03629, E03630]
keywords: [Qwen3-0.6B, constant prefix, normalization outlier, initial token, high channel, energy guard, fixed trajectory]
---

# Eleven initial positions contained every exceptional row in ten Q10 traces

Use [the same ten histories](O0217-energy-guard.md) including p1001. Take the maximal initial run of identical input IDs, counting inputs only through the predictor of the last target. Nine runs have length one. In wiki23 the first three IDs are 284, 284, 76325 and the two initial states match at all 57 stages. The [marked positions](../../bench/akita-opening-chain/results/prefix-energy/marked.csv) include six distinct first token IDs. The [sample](../../bench/akita-opening-chain/results/prefix-energy/fixed.csv) includes overlapping requests.

| Positions | Rows | Peak S | Peak absolute X | Peak absolute high | Nonzero high | Dense exceptions | Nonadjacent exceptions | Marked edges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial run | 627 | 70874339147221 | 8348279 | 127 | 11941 | 450 | 561 | 553 |
| Remaining | 481707 | 1413747256601 | 618725 | 9 | 1160691 | 0 | 0 | 0 |

Exception counts agree at q=65437 and q=65536 on these inputs. Splitting after just one position leaves 51 nonadjacent exceptions and 49 marked edges in wiki23. Each edge joins two successive stages at the same position. Almost all nonzero high entries remain outside the initial run. A smaller energy estimate alone does not remove those entries.

See the [reproduction](../../bench/akita-opening-chain/research/prefix-energy/README.md) and [induction hypotheses](../intents/I0515-prefix-energy.md). The counts come from original trajectories. They do not assert those energy limits on other tokens, other inference rules or other models. A complete proof still covers initialization and all required prefix predictions, the suffix energy checks and any fallback.
