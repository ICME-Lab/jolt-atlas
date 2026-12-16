---
id: O0160
from: [I0392, I0399, I0406, I0423, I0430, I0431, F2937, F2941, F2942, F2943, F2944, F2945, F2946, F2947, O0132, O0148, O0159, E03003, E03004, E03005, E03008]
keywords: [Gated DeltaNet, Qwen3.5-9B, Qwen4-35B-A3B, feedback, paired energy, clock budget, expected RMS, exponent window]
---

# Full feedback under independent keys favors nine exponent steps

Use the [bias-only inputs](O0159-retention-energy.md) of 1728 heads at 4096 steps with the same 32-bit phase, 16-bit midpoint index, constant gate 1/2 and 2^W H=131072. Take independent isotropic unit keys in dimension K and independent fair signed values. Keep the identical key and value draws in the candidate with expiration and the full real reference. There is no innovation rounding or query rounding. Propagate the [expected Gram matrix](../intents/I0431-feedback-gram.md) including the effect of all preceding deletions. Measure RMS state discrepancy divided by RMS reference state, separately for each head.

At K=128 the [head statistics](../../bench/akita-opening-chain/results/feedback-gram/summary.csv) are

| Model | W | H | Mean | 95th percentile | Maximum | Heads better than W=12 |
|---|---:|---:|---:|---:|---:|---:|
| 9B | 8 | 512 | 0.002061 | 0.003520 | 0.003954 | 743/768 |
| 9B | 9 | 256 | 0.001430 | 0.002190 | 0.002758 | 758/768 |
| 9B | 10 | 128 | 0.001998 | 0.003387 | 0.004089 | 759/768 |
| 9B | 12 | 32 | 0.007603 | 0.012565 | 0.015828 | — |
| 35B | 8 | 512 | 0.001996 | 0.003509 | 0.004031 | 897/960 |
| 35B | 9 | 256 | 0.001415 | 0.002221 | 0.002692 | 914/960 |
| 35B | 10 | 128 | 0.002019 | 0.003294 | 0.004547 | 918/960 |
| 35B | 12 | 32 | 0.007543 | 0.013088 | 0.021463 | — |

Among W=5 through 12 the mean selects W=9 for K=16 and 128 on both models, and W=8 for K=1. In every case W=9 minimizes the 95th percentile, maximum and pooled error ratio. Choosing the optimum separately per head on this same distribution gives means 0.001204 and 0.001158 at K=128. The extra gain requires a schedule and gives no protection against changed activations.

The [check](../../bench/akita-opening-chain/research/feedback-gram/README.md) agrees with 30 exhaustive short examples within 10⁻¹². Each absolute RMS is below the deterministic bound within floating precision. Its W=10 optimum in O0159 concerns a different objective with an allowance in the denominator. The expected error here depends on a synthetic input distribution, including independent directions. Neither objective establishes a model quality result. The codes for the key and query still need a precision budget of their own.
