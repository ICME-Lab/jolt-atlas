---
id: O0153
from: [I0327, I0406, I0414, I0418, I0419, I0425, F2874, O0145, O0149, O0151, O0152, E02959, E02966, E02970]
keywords: [non-dyadic gains, exponential lookup, direct gap, Qwen3-0.6B, BF16 quality, score scaling, shifted exceptions]
---

# A fixed gain multiplier moves the quality and gap tradeoff between dyadic grids

In the [validation experiment](../../bench/akita-opening-chain/research/grid-scale/README.md), keep the two seven-bit output shifts and the direct shaped root divisor. Alter just the balanced Q/K gains and the exponential table at registration. Restoring the new unit there takes no extra per-score rescaling. One shared table suffices across all layers. Rounding still changes the model. [F2874](../Akita/HeadBudget.lean) explains only the continuous cancellation. For a direct gap table of 65536 labels the zero tail from T onward permits shifts by 65536−T.

| γ | T | Mean KL from BF16 | Top changes / 1536 | Peak gap | Gaps ≥ 65536 | Maximum class |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8533 | 0.006623 | 66 | 44803 | 0 | 0 |
| 19/16 | 12032 | 0.005142 | 56 | 63085 | 0 | 0 |
| 20/16 | 13332 | 0.004988 | 46 | 70253 | 29 | 1 |
| 22/16 | 16132 | 0.004238 | 49 | 84907 | 4053 | 1 |
| 24/16 | 19198 | 0.003746 | 44 | 100584 | 109604 | 1 |
| 28/16 | 26130 | 0.003531 | 48 | 136112 | 4407637 | 2 |
| 2 | 34129 | 0.002950 | 41 | 179073 | 35808695 | 4 |
| 40/16 | 53327 | 0.002524 | 36 | 279571 | 751151772 | 18 |

There are 4935712768 live pairs. At γ=1 replacing only the original b77 exponent index shift by direct indexing changes mean KL by −0.000026 [−0.000596,0.000535]. At γ=24/16 with direct indexing the change from b77 is −0.002903 [−0.003484,−0.002325]. The latter improves KL on all 12 windows. At γ=19/16 and 2 the Q10 phase controls have KL 0.005201 and 0.003050. See [all arms](../../bench/akita-opening-chain/results/grid-scale/summary.csv) and [per-window outcomes](../../bench/akita-opening-chain/results/grid-scale/validation.csv).

These are teacher-forced validation diagnostics with repeated model selection. They leave task and generation quality unresolved. The [direct construction](../intents/I0327-direct-gaps.md) needs an exact exception rule or a wider domain. For example even the γ=1 gains can exceed this alphabet on local operator inputs. The [late table cost](../intents/I0340-window-cost.md) depends on the padded size and the number of publicly encoded exceptions. The measured peaks can guide this choice without being trusted bounds.
