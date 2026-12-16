---
id: O0147
from: [I0399, I0406, I0417, I0421, O0146, E02928, E02929, E02930]
keywords: [Qwen3.5-9B, Qwen4-35B-A3B, recurrent clock, slow forgetting, softplus, repeated gate, zero increment]
---

# A small recurrent mantissa retains long decay when the phase is precise

Use the [recorded coefficients](O0146-qwen-gates.md) and the [fine clock](../intents/I0421-fine-clock.md). [Reproduction and metrics](../../bench/akita-opening-chain/research/fine-clock/README.md) use no token inputs.

## Range checks

The [sweep](../../bench/akita-opening-chain/results/fine-clock/rates.csv) covers 113246208 central head-input pairs and 736100352 endpoint pairs in the positive linear tail. Each central point and every selected tail endpoint satisfies the affine error allowance against a binary64 reference clipped at 16. Maximum absolute errors in bits are 0.00035522 and 0.00058648 respectively. The exponent-three mark causes 1317633 central saturations on 9B and 2144889 on 35B. Saturation differs from the reference decision at 19 and 29 central points. The tiny branch rounds 1456976 and 817356 central rates to zero. They are within the additive error allowance. These counts are weighted by the grid, without assumptions about the frequency of any logit.

## Retention before any change in upstream activations

Keep the pre-bias projection at zero and the learned bias constant. Compare to real retention with the original bias. All candidates use the same Q10 input, 32 through 64 state mantissa, midpoint table and W=12. For fixed widths round the ideal grid increment to the given number of fractional bits. The final row uses the normalized pair and a 59-bit phase. Ten 9B and three 35B biases change on this input grid.

| Fractional policy | Zero increments on 9B / 768 | Zero increments on 35B / 960 | Worst absolute 35B retention error after 2²⁰ steps | Mean absolute 35B error near one bit |
|---|---:|---:|---:|---:|
| 8 | 110 | 183 | 1.000000 | 0.109826 |
| 12 | 2 | 19 | 1.000000 | 0.018809 |
| 16 | 0 | 4 | 0.931820 | 0.003910 |
| 20 | 0 | 1 | 0.181861 | 0.001902 |
| Fine | 0 | 0 | 0.002886 | 0.001494 |

The last column uses the floor of the time to one bit of ideal log decay, clipped to [1,2²⁰]. At this horizon the 9B mean absolute error is 0.001690 for both 20 bits and fine, despite rate-only errors of 0.00002128 and 0.00000347. Precision can stop helping after the state mantissa is rounded. See [per-head values](../../bench/akita-opening-chain/results/fine-clock/bias.csv) and the [summary](../../bench/akita-opening-chain/results/fine-clock/summary.csv).

These are constant-gate sensitivity tests. Learned input fluctuations can change the lifetimes. No sequence distribution, end-to-end accuracy, unrounded activation agreement or proof time follows from this comparison.
