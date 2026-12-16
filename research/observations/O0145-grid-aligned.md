---
id: O0145
from: [I0165, I0244, I0327, I0406, I0410, I0414, I0418, I0419, F2749, F2757, F2803, F2805, O0135, O0138, O0142, O0143, O0144, E02887, E02892, E02908, E02911]
keywords: [Qwen3-0.6B, RMSNorm, reciprocal precision, shaped division, rotary embedding, validation, KL divergence, gap alphabet]
---

# Two ways to spend the same final rotation width

Repeat the [validation screen](O0142-grid-attention.md) on the 1536 WikiText-2 positions, holding the mixed weights and the [high-precision mass grid](../intents/I0414-mass-grid.md) fixed unless specified. Round the small gains directly at Q8. The two combinations of reciprocal and phase bits in the first two rows share a total final shift of 32. The [direct division](../intents/I0419-root-grid.md) divides the fused numerator using the integer root. Here KL in nats compares next-token distributions from the original BF16 checkpoint, and the last two columns count changes in the most likely token.

| Profile | KL | Largest score gap | Changes | Changes at margin ≥ 1 |
|---|---:|---:|---:|---:|
| Q16 reciprocal, Q8 phase | 0.001795 | 731835688 | 32 | 0 |
| Q14 reciprocal, Q10 phase | 0.001737 | 731527209 | 31 | 0 |
| Direct Q10 phase | 0.001753 | 731463402 | 31 | 0 |
| Shaped Q10 phase | 0.001734 | 731344654 | 30 | 0 |
| Shaped Q8 phase, shifts 4/4 | 0.001916 | 2859424 | 33 | 0 |
| Shaped Q8 phase, shifts 5/5 | 0.002622 | 713682 | 40 | 0 |
| Shaped Q8 phase, shifts 5/7 | 0.004095 | 176567 | 54 | 0 |
| Shaped Q8 phase, shifts 7/7 | 0.011582 | 45493 | 84 | 0 |
| Shaped Q8 phase, shifts 6/8 | 0.010475 | 44882 | 87 | 2 |
| Shaped Q8 phase, shifts 8/8 | 0.038504 | 11733 | 156 | 6 |

At Q10 phase, replacing the exact root division by its grid shifted mean KL by −0.000019, paired window interval [−0.000043,+0.000007]. Of 9633792 Q/K rows, 685557 took the small branch and none needed the wide branch. At shifts 5/7 all were in the interior. At shifts 4/4 just 88 were small. The observed gaps at 7/7 all fit the 16-bit alphabet. This says nothing about unseen inputs. The [shifted exception method](../intents/I0327-direct-gaps.md) is still relevant.

With the Q16 reciprocal and Q8 phase, returning projection weights to uniform Q10 gave 0.005540, while changing to a Q6 gate activation alone gave 0.002197. The sample does not establish that each decimal difference transfers to a new corpus or model. The reciprocal width changes also require independent root and range checks. No complete verifier or cost measurement is part of this comparison.

See [settings and trace](../../bench/akita-opening-chain/research/grid-aligned/README.md) and [all 20 summaries](../../bench/akita-opening-chain/results/grid-aligned/summary.csv).
