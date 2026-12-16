---
id: O0143
from: [I0184, I0406, I0412, I0413, I0418, F2749, F2794, F2795, F2796, F2797, O0137, O0142, E02885, E02895, E02896, E02897]
keywords: [Qwen3-0.6B, RoPE, bilinear form, isotropic error, causal triangle, alternating minimization, precision, activation calibration]
---

# Even the full bilinear score loss can misorder logit errors

Use all 8390656 causal position pairs in a 4096-token triangle, 64 frequencies, 28 layers and a [fixed BF16 × Q20 target](O0137-grid-phase.md). Measure relative Frobenius error over the entire pre-round score operator from query and key inputs after normalization and before gain. The [linear-time contractions](../intents/I0418-phase-gram.md) passed 64 explicit small comparisons. The fitted columns use the same phase and total shift with a new alternating fit of query and key gains at each frequency and layer.

| Grid | Original score error | Refit | Blocks improved of 1792 | Original output cap | Refit cap |
|---|---:|---:|---:|---:|---:|
| Joint 6 | 0.080270 | 0.041193 | 1635 | 1597440 | 4126720 |
| Joint 10 | 0.021226 | 0.011739 | 1637 | 1598976 | 7260672 |
| Joint 14 | 0.006554 | 0.006039 | 1727 | 1599057 | 1562904 |
| Q10/Q4 | 0.044400 | — | — | 1600896 | — |
| Q5/Q5 | 0.025953 | 0.021296 | 1766 | 1601024 | 3354624 |
| Q7/Q7 | 0.006461 | 0.005986 | 1055 | 1600896 | 2281728 |
| Q8/Q8 | 0.003235 | 0.003000 | 817 | 1600896 | 1583744 |
| Q8/Q10 | 0.001386 | 0.000766 | 540 | 1600896 | 2095296 |

The unmodified joint 10 beats both Q10/Q4 and Q5/Q5 by this score measure while giving higher KL than both in [O0142](O0142-grid-attention.md). The ordering still fails after including both roles and all position pairs. This metric assumes no data distribution. It ignores key and query geometry on actual inputs, removal of a common shift in each row, output rounding, attention weights and downstream effects. The increase in the Q14 reciprocal output bound in several fits is also a potential proof cost. These caps are conservative bounds conditional on signed inputs within 2²³. The refits have no global optimality guarantee.

See [reproduction and units](../../bench/akita-opening-chain/research/phase-gram/README.md) and [exact integer totals](../../bench/akita-opening-chain/results/phase-gram/totals.csv).
