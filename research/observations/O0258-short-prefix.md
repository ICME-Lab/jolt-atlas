---
id: O0258
from: [I0001, I0406, I0432, I0521, I0523, I0533, I0543, F3651, F3652, F3653, F3654, F3655, F3656, F3657, O0213, O0238, O0248, E03839, E03842, E03923]
keywords: [Qwen3-0.6B, integer inference, RMSNorm, discrete divisor, GSM8K, exact prefix, fixed histories, paired accuracy, generation]
---

# The one-refinement E=24 trajectory kept 660 eligible answers

The [fixed controls](../../bench/akita-opening-chain/results/short-prefix/fixed.csv) repeat once24 in [O0248](O0248-level-history.md). All 1,339,895,808 normalized integers from 57 calls at each of 22,956 positions matched the separate C++ decisions. All 64 prediction digests and mean losses across 17,375 targets matched as well. The [edge checks](../../bench/akita-opening-chain/results/short-prefix/boundary.csv) additionally cover 276 artificial rows. Those comparisons test parts of an implementation. They do not prove the field relation for an arbitrary proposed output.

Use the same 1,063 non-thinking GSM8K problems as [O0213](O0213-quality-confirm.md), question ranks 256 through 1318, shared seed 2979, temperature 0.7, top 20 then mass 0.8, at most 512 sampled tokens. Keep original cached BF16 and r20 generations. Compare the one-refinement model autoregressively, including its exact residual, shifted mass, rounded V, two-digit Up and Down and the raw Gate labels. Count every question. A strict answer needs a stop and the right value in the last simple box. For eligibility require all shifted integer addresses below 131072.

| Rule | Stops | Strict | Eligible | Final number | Peak address |
|---|---:|---:|---:|---:|---:|
| BF16 | 1033 | 653 | 653 | 659 | — |
| r20 | 1034 | 660 | 660 | 668 | 116861 |
| once24 | 1030 | 660 | 660 | 668 | 115610 |

Only 143 once24 streams match the BF16 token sequence exactly. The equality in success count against r20 includes 162 questions on which the two success indicators differ.

| Eligible once24 versus | Wins | Losses | Change in points | Paired 95% | Lower sensitivity |
|---|---:|---:|---:|---|---:|
| BF16 | 86 | 79 | +0.659 | [−1.693,+3.010] | −2.9654 |
| r20 | 81 | 81 | 0 | [−2.352,+2.352] | −3.7640 |

The [paired intervals](../../bench/akita-opening-chain/results/short-prefix/quality.csv) resample whole questions using the exact bootstrap polynomial. Retain the earlier tail allocation 1/6000 and 49/6000 for the conservative one-sided sensitivity calculation. Against BF16 this clears illustrative three- and five-point margins, narrowly for three. It does not clear one point. These questions have been reused in exploration. Neither a general quality threshold nor a fresh selection guarantee follows. No generation lengths are credited to proof work on fixed targets.

See [driver and audit](../../bench/akita-opening-chain/research/short-prefix/README.md), [individual grades](../../bench/akita-opening-chain/results/short-prefix/items.csv), [totals](../../bench/akita-opening-chain/results/short-prefix/summary.csv), [batch checks](../../bench/akita-opening-chain/results/short-prefix/batches.csv) and [independent decoding](../../bench/akita-opening-chain/results/short-prefix/audit.log).
