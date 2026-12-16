---
id: O0151
from: [I0406, I0413, I0418, I0419, I0425, O0142, O0143, O0145, O0149, O0150, E02943, E02944, E02946, E02948, E02950, E02953, E02958]
keywords: [Qwen3-0.6B, QK normalization, rotary embedding, gain balance, fitted gain, integer inference, paired KL]
---

# Pairwise gain changes matter more at coarse precision

Reuse twelve [WikiText-2 validation windows](O0145-grid-aligned.md) and score 1536 teacher-forced positions against BF16. Hold projection codes, activation precision and Softmax policy fixed within each comparison. The first four rows change the Q/K gain codes according to [the bilinear fit](O0143-phase-gram.md). The last five use the reciprocal pair rule of [I0425](../intents/I0425-head-budget.md) with Euclidean norms of the BF16 gain pairs and the indicated shifts. There is no clipping in that rule on this checkpoint.

| Control | Original KL | Modified KL | Paired 95% interval for change | Lower KL windows | Modified top changes | Largest modified gap |
|---|---:|---:|---:|---:|---:|---:|
| Q8/Q10 | 0.001737 | 0.001721 | [−0.000066,0.000040] | 8 | 32 | 731562566 |
| Joint 10 | 0.006548 | 0.002732 | [−0.004282,−0.003318] | 12 | 34 | 730644301 |
| Q5/Q5 | 0.005786 | 0.003306 | [−0.002989,−0.002005] | 12 | 43 | 742532845 |
| Joint 14 | 0.002234 | 0.001931 | [−0.000462,−0.000163] | 11 | 33 | 730593697 |
| 4/4 | 0.001916 | 0.001910 | [−0.000083,0.000075] | 7 | 31 | 2858138 |
| 5/5 | 0.002622 | 0.002127 | [−0.000649,−0.000346] | 11 | 31 | 713766 |
| 5/7 | 0.004095 | 0.002860 | [−0.001460,−0.001012] | 12 | 38 | 178634 |
| 6/6 | 0.004273 | 0.002999 | [−0.001621,−0.000923] | 12 | 41 | 178556 |
| 7/7 | 0.011582 | 0.006650 | [−0.006444,−0.003604] | 12 | 60 | 44757 |

The substantial local Q8/Q10 improvement in [O0150](O0150-grid-frozen.md) does not clearly transfer to the full model. The coarse joint 10 improvement is larger but one K code range grows materially. At 7/7 the peak observed gap fits 16 bits in both arms, and BF16 top changes fall from 84 to 60. The near equality of balanced 5/7 and 6/6 is consistent with cancellation of the role-dependent factors before rounding. Rounding the gains and shaped divisors still distinguish them.

[Replay](../../bench/akita-opening-chain/research/grid-balance/README.md), [per-window scores](../../bench/akita-opening-chain/results/grid-balance/validation.csv), [coefficient checks](../../bench/akita-opening-chain/results/grid-balance/gains.csv) and [paired data](../../bench/akita-opening-chain/results/grid-balance/summary.csv) document this validation comparison. The intervals exclude neither selection bias nor possible differences on unseen windows. No proof timing or general reasoning accuracy was evaluated.
