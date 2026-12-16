---
id: O0154
from: [I0327, I0340, I0406, I0418, I0419, I0425, I0426, I0427, F2891, F2892, O0149, O0151, O0152, O0153, E02969, E02972, E02973, E02976, E02978, E02981, E02982]
keywords: [Qwen3-0.6B, BF16 quality, direct score gap, exponential table, signed key overflow, paired gain repair, teacher forcing]
---

# A second sample separates the exponential domain from the physical key range

Use the [O0149 prefixes](O0149-grid-holdout.md) after the [validation study](O0153-grid-scale.md). The 24 prefixes supply 3072 scored predictions, 1703 of them at strong margins. They contain 9871425536 live scores across all 28 layers. Each model uses the same mixed projection weights. See the [protocol](../../bench/akita-opening-chain/research/grid-transfer/README.md), [totals](../../bench/akita-opening-chain/results/grid-transfer/summary.csv) and [paired intervals](../../bench/akita-opening-chain/results/grid-transfer/paired.csv).

| γ | Forward KL | Top changes | Strong changes | Largest gap | ≥65536 | ≥131072 | ≥262144 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 with b77 index | 0.006809 | 173 | 0 | 46121 | 0 | 0 | 0 |
| 1 | 0.006766 | 179 | 2 | 46513 | 0 | 0 | 0 |
| 19/16 | 0.005196 | 150 | 0 | 65120 | 0 | 0 | 0 |
| 20/16 | 0.004830 | 148 | 0 | 72595 | 42 | 0 | 0 |
| 24/16 | 0.004098 | 139 | 0 | 104686 | 186847 | 0 | 0 |
| 26/16 | 0.003856 | 130 | 0 | 124011 | 1769667 | 0 | 0 |
| 28/16 | 0.003652 | 129 | 0 | 142138 | 8241810 | 24 | 0 |
| 2 | 0.003063 | 118 | 0 | 185236 | 66979898 | 21879 | 0 |
| 40/16 | 0.002744 | 115 | 0 | 292123 | 1369538619 | 9931620 | 41 |

At 26/16 the KL change from b77 is −0.002953 [−0.003261,−0.002661]. At 28/16 relative to 26/16 the difference is −0.000203 [−0.000446,0.000030]. At 40/16 relative to the fine shaped10 control the KL penalty persists. At γ=2 changing Q8 phases to Q10 gives KL 0.003130 and 122 top changes. The high-table geometry makes the [exact endpoint search](../intents/I0427-bucket-end.md) useful even though the neural arithmetic itself is independent of this choice.

## A real range failure and a four-integer change

With [the joint 10 refit](O0152-head-budget.md) every prefix exceeds magnitude 2097152 for a key code at layer 0. No other layer does. The peak of 2354107 occurs at test offset 252000. The unmodified Q14 path with the same phases and original gains had KL 0.007225. The refit reduces KL to 0.003175 but would overflow a signed 22-bit field in these tests. Inference used wider storage throughout.

Replace only (0,3,4667,60) by (0,36,389,5) at frequency 50 of that layer. The maximum absolute key falls to 468071. KL is 0.003155 and the paired change from refit is −0.00001985 [−0.00005517,0.00001467]. BF16 top changes rise from 128 to 130. Neither arm changes a strong-margin prediction. The [layer observations](../../bench/akita-opening-chain/results/grid-transfer/trace.csv) complement the general local range certificate from O0152. The largest repaired raw gap is still 763120549. Improving one coefficient bound alone cannot make those scores directly small.

These are paired teacher-forced diagnostics on a familiar corpus. The [BF16 quality question](../intents/I0406-bf16-quality.md) also requires generation evidence. No test result licenses using an observed peak as a universal bound.
