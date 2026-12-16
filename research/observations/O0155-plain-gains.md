---
id: O0155
from: [I0392, I0406, I0425, I0426, I0428, F2880, F2881, F2884, F2885, F2903, F2914, F2916, F2922, F2923, O0132, O0146, O0152, E02980, E02984, E02985, E02987]
keywords: [partial RoPE, Qwen3.5-9B, Qwen4-35B-A3B, BF16, QK gain, integer grid, paired factors, direct alphabet]
---

# Exact factor selection sharply reduces coefficient error with a much smaller change in the rounding bound

The [slice study](O0146-qwen-gates.md) gives the Q/K gains at all eight and ten ordinary attention layers of the two models. Take Q10 inputs to a direct root with eight extra shift bits on both roles. Keep the Q8 gains and phases on rotated coordinates. At the other 192 positions replace a multiple of 256 by an arbitrary signed integer in the permitted range. Compare balanced multiples of 256, balanced single integers and the [certified factor pair](../intents/I0428-plain-gains.md). Use at most six scales for the [shared histogram](../intents/I0426-unit-columns.md). See the [method](../../bench/akita-opening-chain/research/plain-gains/README.md), [layers](../../bench/akita-opening-chain/results/plain-gains/layers.csv) and [other budgets](../../bench/akita-opening-chain/results/plain-gains/summary.csv).

| Model | Gap bits | Range of n for γ=n/256 | Product error Q8 → Q16 → fit | Sum of scalar bounds per layer in exponent units |
|---|---:|---:|---:|---:|
| 9B | 16 | 263–343 | 1.294e−3 → 3.091e−6 → 2.096e−9 | 70.804 → 62.958 → 62.946 |
| 9B | 17 | 378–492 | 8.919e−4 → 2.564e−6 → 2.362e−9 | 49.304 → 43.865 → 43.854 |
| 35B | 16 | 318–415 | 1.045e−3 → 4.449e−6 → 7.241e−9 | 58.882 → 52.561 → 52.534 |
| 35B | 17 | 455–595 | 7.842e−4 → 2.921e−6 → 4.747e−9 | 41.570 → 36.637 → 36.618 |

The common coefficient cap is 177151 at 16 bits and 253922 at 17 bits. Across these six-unit arms the largest certified gap is 65480 and 131065 respectively. Neither requires any position-level shift for admissible inputs. At 17 bits the paired fit uses unequal absolute values at 645/1536 and 1912/1920 unrotated positions. The physical integer multiplier can require a signed 19-bit representation. A Q16 fractional grid does not imply an int16 coefficient. Budget the public constant and any loss of a fast shift accordingly.

Balance to a finer grid buys most of the reduction of this particular bound. Further minimizing the product error alone has limited effect because of the final two output rounds. Even the smaller sums are loose. They permit every component to attain the whole head's normalized amplitude simultaneously. These are deterministic coefficient results conditional on the proposed rules. They do not establish logit, reasoning or end-to-end proof quality for either hybrid. The separate Qwen4 selection path is outside this calculation.
