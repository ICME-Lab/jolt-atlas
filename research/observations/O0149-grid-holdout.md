---
id: O0149
from: [I0327, I0406, I0410, I0414, I0419, O0136, O0138, O0142, O0145, E02908, E02924, E02938, E02939]
keywords: [Qwen3-0.6B, BF16, integer inference, held-out tokens, paired bootstrap, RMSNorm, query key gap, shifted gaps]
---

# An aligned RMS grid transfers to separate windows, with a cost to narrowing scores

After [the validation screen](O0145-grid-aligned.md), E02908 fixed the arms and 24 separate WikiText-2 raw test windows. Use the same [Qwen3 checkpoint](O0136-grid-quality.md) and MLX BF16 reference. The 3072 teacher-forced targets are disjoint from O0136. This is a further sample of a familiar corpus. [Procedure](../../bench/akita-opening-chain/research/grid-holdout/README.md) and [all per-window data](../../bench/akita-opening-chain/results/grid-holdout/test.csv) specify the replay.

| Arm | Forward KL | BF16 top changes | Changes at 1703 strong margins | Correct of 3072 | NLL | Largest gap code |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 0 | 0 | 1282 | 3.083704 | — |
| Compact Q10 | 0.056853 | 412 | 18 | 1323 | 3.060479 | — |
| Compact mixed | 0.051955 | 389 | 13 | 1311 | 3.061454 | — |
| Fine mixed | 0.002190 | 118 | 0 | 1292 | 3.076544 | — |
| Joint 10 raw | 0.007222 | 157 | 0 | 1289 | 3.090336 | 761137504 |
| Joint 10 grid | 0.007225 | 156 | 0 | 1289 | 3.090036 | 759176274 |
| Q14 reciprocal, Q8/Q10 | 0.001897 | 110 | 0 | 1291 | 3.083729 | 762188396 |
| Direct Q8/Q10 | 0.001891 | 111 | 0 | 1291 | 3.083540 | 762104057 |
| Shaped Q8/Q10 | 0.001894 | 108 | 0 | 1291 | 3.083867 | 761987409 |
| Shaped Q8/Q8, shifts 4/4 | 0.002124 | 109 | 0 | 1290 | 3.083846 | 2964757 |
| Shifts 5/5 | 0.002669 | 118 | 0 | 1291 | 3.084855 | 739280 |
| Shifts 5/7 | 0.004357 | 141 | 0 | 1296 | 3.090271 | 184274 |
| Shifts 7/7 | 0.012558 | 187 | 3 | 1298 | 3.086396 | 45957 |

The mixed projection codes are unchanged from compact mixed through the last row, with Q10 gate and tied embedding and Q12 for the other projection matrices. Gains, phase, reciprocal, activation precision and Softmax differ between families. The direct and shaped Q8/Q10 pair isolates [the division grid](../intents/I0419-root-grid.md). The last four rows share Q8/Q8 and vary only the shifts, with matching exponent index shifts.

- Direct minus shaped KL is −0.00000249 [−0.00002156,0.00001626]. Shaped minus fine mixed KL is −0.000296 [−0.000411,−0.000193]. These are paired length-stratified window intervals. Shaped minus BF16 NLL is 0.000162 [−0.001595,0.001897].
- Compact Q10 has the best label accuracy here while disagreeing with BF16 most often. Its NLL difference from BF16 is −0.023225 [−0.041445,−0.005331]. Preservation of the original distribution and prediction of the observed continuation are different targets. Neither measures multi-step reasoning.
- With shifts 5/7, 67087599 of 9871425536 visible gap codes reached 65536. At 7/7 none did, with 46 more BF16 top changes and three strong-margin changes. The absence of overflow here gives no guarantee for untested inputs. At 4/4 every observed gap fits in 22 bits. Exact [shifted exceptions](../intents/I0327-direct-gaps.md) and other score representations should be costed against lower precision.

See [arm totals](../../bench/akita-opening-chain/results/grid-holdout/summary.csv), [paired intervals](../../bench/akita-opening-chain/results/grid-holdout/paired.csv) and [range counts](../../bench/akita-opening-chain/results/grid-holdout/counts.csv). Results give no inference quality or proof-cost guarantee for hybrid models.
