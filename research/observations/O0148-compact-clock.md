---
id: O0148
from: [I0406, I0417, I0421, I0422, O0146, O0147, E02931, E02933, E02934, E02937]
keywords: [Gated DeltaNet, fractional phase, two-word clock, endpoint error, Qwen3.5-9B, Qwen4-35B-A3B]
---

# A shorter phase retains the bias-only response but the start phase matters

Repeat [the constant-gate control](O0147-fine-clock.md) with a 32-bit phase, rounding the normalized product to nearest. The [branch census](../../bench/akita-opening-chain/results/compact-clock/range.csv) counts 7563137 zero increments on the 9B central grid and 8105250 on the 35B grid. Positive tail endpoints never give zero. The central absolute error after clipping to 16 peaks at 0.00035522 bits.

At the learned biases alone no increment is zero. The largest rate change from the fine clock is 2⁻³³ bits. Starting with phase zero and using the 11-bit index, all 1728 short retention values agree with the 59-bit version at both tested horizons. Other inputs or initial phases can cross different rounding boundaries.

For each head take the time to one bit of decay from [O0147](O0147-fine-clock.md), then sweep 4096 equally spaced initial phases. Use H=32, W=12. Report absolute errors from real retention at the same step count with the original bias.

| Model | Index bits | Maximum from phase zero | Mean over phases and heads | Maximum over phases and heads |
|---|---:|---:|---:|---:|
| 9B | 11 | 0.006895 | 0.002826 | 0.018661 |
| 9B | 16 | 0.006895 | 0.002810 | 0.018661 |
| 35B | 11 | 0.007705 | 0.002698 | 0.019071 |
| 35B | 16 | 0.007705 | 0.002682 | 0.019071 |

Increasing phase index width alone does little for these maxima. Actual activations and phase trajectories are unknown. See [replay](../../bench/akita-opening-chain/research/compact-clock/README.md), [per-head results](../../bench/akita-opening-chain/results/compact-clock/bias.csv) and [aggregate](../../bench/akita-opening-chain/results/compact-clock/summary.csv).
