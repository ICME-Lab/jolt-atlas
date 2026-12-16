---
id: O0139
from: [I0038, I0406, I0410, O0135, O0136, O0138, E02835, E02842, E02859, E02863, E02871, E02876]
keywords: [Qwen3-0.6B, ARC, option order, position bias, BF16, paired evaluation, reasoning, fixed point]
---

# Four answer orders expose a source of variation in the reference

Choose 128 four-way ARC science questions in each split by SHA-256 of the ID, independent of all scores. Compare the same questions and all cyclic orders under the [four inference profiles](../../bench/akita-opening-chain/research/grid-choices/README.md). Only one next-token read from each non-thinking chat prompt enters the score. The ensemble averages logits after mapping letters back to content. All columns except mass are counts out of 128. Changes count choices differing from the base even if both were wrong.

| Split | Profile | Original order correct | Ensemble correct | Ensemble changes | All orders correct | Letter mass |
|---|---|---:|---:|---:|---:|---:|
| Easy | BF16 | 61 | 97 | 0 | 16 | 0.899 |
| Easy | Compact Q10 | 56 | 99 | 9 | 13 | 0.817 |
| Easy | Compact mixed | 63 | 99 | 9 | 12 | 0.860 |
| Easy | Fine mixed | 60 | 97 | 2 | 17 | 0.904 |
| Challenge | BF16 | 27 | 69 | 0 | 2 | 0.828 |
| Challenge | Compact Q10 | 26 | 72 | 6 | 0 | 0.716 |
| Challenge | Compact mixed | 26 | 73 | 15 | 0 | 0.766 |
| Challenge | Fine mixed | 28 | 70 | 4 | 2 | 0.837 |

[Per-item decisions](../../bench/akita-opening-chain/results/grid-choices/items.csv) expose how large the effect is in the high-precision control. Only 18 of 256 problems received the same content choice for every order in BF16. Four Challenge ensemble maxima were tied. The paired comparisons retain the deterministic tie convention. Mass means total unrestricted probability on the four letter tokens, averaged over orders and questions.

The compact mixed arm has more correct ensemble answers on both subsets, with 24 decisions different from BF16. On Challenge alone it gained six and lost two, a difference of +3.125 percentage points with a 95% paired percentile interval of [−0.781,+7.813]. For fine mixed the Easy interval was [−2.344,+2.344] and the Challenge interval [−1.563,+3.125]. It changed six of the 256 ensemble decisions. See [all comparisons](../../bench/akita-opening-chain/results/grid-choices/paired.csv) and [profile totals](../../bench/akita-opening-chain/results/grid-choices/summary.csv).

The finer arithmetic with unchanged projection codes tracked more reference decisions and recovered letter probability. These observations agree in direction with the prefix comparisons in [O0136](O0136-grid-quality.md). Different prompt policies, reasoning tokens and free responses could yield different outcomes. High variability across answer orders makes this an inadequate sole quality criterion.
