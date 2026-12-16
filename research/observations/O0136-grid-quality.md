---
id: O0136
from: [I0038, I0053, I0406, I0408, I0409, I0410, O0135, E00383, E02829, E02830, E02831, E02833, E02834, E02838, E02840, E02843, E02850, E02852]
keywords: [Qwen3-0.6B, BF16 reference, paired evaluation, fixed point, KL divergence, top token, nonlinear precision, WikiText-2]
---

# Operator precision changes the value of a weight grid

Compare all candidates to the same MLX-LM BF16 checkpoint on the same 3072 next-token positions. [Evaluation and versions](../../bench/akita-opening-chain/research/grid-quality/README.md) describe 24 disjoint test windows and separate free responses. The compact Q10 control reproduced all 768 earlier predictions and six mean losses. Only the new windows enter the following [summary](../../bench/akita-opening-chain/results/grid-quality/summary.csv).

All projection labels refer to the seven Q/K/V/O/gate/up/down matrices. Mixed uses Q12 for six and Q10 for the gate. The two capped arms are the original contiguous conversions in [O0135](O0135-digit-budget.md), leaving the tied vocabulary intact. The floating-point controls change only those projection weights. All integer arms keep Q10 tensors. Compact uses Q14 reciprocal precision, Q4 rotary constants and gate, and Q7 exponentials capped at 127 with address stride 16. Fine uses Q16 reciprocal precision, Q10 rotary constants and gate, and Q12 exponentials with unit address stride. These settings refer to the earlier runner's address units.

| Arithmetic | Projections | Mean KL | Top changes | Changes at margin ≥ 1 | Next tokens correct | Label loss |
|---|---|---:|---:|---:|---:|---:|
| BF16 | Original | 0 | 0 | 0 | 1437 | 2.77268 |
| BF16 | Q10 | 0.005389 | 127 | 0 | 1432 | 2.76997 |
| BF16 | Mixed | 0.001799 | 74 | 0 | 1436 | 2.77229 |
| Compact | Q8 | 0.123540 | 517 | 63 | 1419 | 2.80901 |
| Compact | Q10 | 0.050145 | 348 | 20 | 1434 | 2.73801 |
| Compact | Mixed | 0.047443 | 349 | 17 | 1440 | 2.74306 |
| Compact | Q12 | 0.046379 | 329 | 14 | 1431 | 2.74356 |
| Compact | Q12 capped, radix 24, width 256 | 0.045727 | 323 | 18 | 1434 | 2.74127 |
| Compact | Q10 capped, radix 20, width 512 | 0.049970 | 344 | 16 | 1425 | 2.74102 |
| Fine | Q10 | 0.005510 | 131 | 0 | 1440 | 2.76376 |
| Fine | Mixed | 0.001967 | 90 | 0 | 1438 | 2.76790 |

## Paired results

- With BF16 arithmetic the mixed grid reduced mean KL from the reference in all 24 windows compared to Q10. The 95% paired percentile interval for the difference was [−0.004013,−0.003184] nats. Under compact integer arithmetic the difference was smaller, with interval [−0.004401,−0.000928]. On these prefixes changing only the projection grid leaves most of the observed divergence in place. KL differences across stages are not additive.
- Holding the mixed projection codes fixed, moving from compact to fine reduced mean KL in every window, with interval [−0.049137,−0.041715]. The maximum token KL went from 2.1047 to 0.0722. Yet the mean label loss rose by 0.02484. Better agreement with the base and lower loss on a particular sample can favor different configurations. There were 1831 strong-margin positions.
- In compact arithmetic, adding the radix-24 cap increased the Q12 weight error. The mean KL difference to ordinary Q12 was −0.000652 with interval [−0.001374,+0.000042]. In isolation this does not establish improvement or equivalence. The analogous radix-20 Q10 difference to ordinary Q10 was −0.000174 with interval [−0.001392,+0.000968].
- The fine mixed arm's next-token accuracy difference to the original was +0.033 percentage points with interval [−0.293,+0.326]. These intervals address the chosen windows. They do not cover other domains, sampling settings or model families.

All arms had one stopped exact response out of ten on the strict generation check. The base sometimes included correct content with explanations. It continued both long retrieval prompts with extra options. A literal-format floor cannot support a conclusion about reasoning. See the [raw outputs](../../bench/akita-opening-chain/results/grid-quality/generation.json).

The fine arithmetic is a diagnostic control. Its wider tables and shifts have separate costs. No complete proof or authenticated model conversion was run here. The next question is which individual operations explain the observed gap and whether their precision fits an economical proof.
