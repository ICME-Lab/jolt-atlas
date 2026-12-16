---
id: O0169
from: [I0265, I0404, I0406, I0443, F3018, F3019, F3020, F3021, E03120, E03121, E03122, E03123, E03124, E03126, E03127]
keywords: [Qwen3-0.6B, SwiGLU, diagonal scale, activation cap, accumulator safety, BF16, folded gain, Cauchy bound]
---

# A short diagonal handles large weight exceptions in the virtual MLP

For all 28 FFNs of the [pinned BF16 checkpoint](../../bench/akita-opening-chain/research/virtual-mlp/README.md), move the post-attention gain into both input matrices before rounding. As in [I0443](../intents/I0443-virtual-swiglu.md), use the radius of the normalized vector before integer scaling. Each matrix has 88080384 input weights across layers. Use integer square roots for every bound, across all output channels. This [static audit](../../bench/akita-opening-chain/results/virtual-mlp/envelope.csv) uses no token traces.

At h=8, Gate total 18, Up total 20, just 7 Gate and 16 Up weights exceed the absolute signed-15-bit maximum 32767. The largest magnitudes are 96768 and 299520 after [plain rounding](../../bench/akita-opening-chain/results/virtual-mlp/gate.csv). All occur in layers 26 and 27 counting from zero. Changing only affected input columns yields the following [diagonal profiles](../../bench/akita-opening-chain/results/virtual-mlp/diagonal.csv).

| h, Gate, Up, Down, label | Pre-scale inputs | Remaining Gate, Up scales | Changed Gate, Up codes in original units | Max stored input weight | Safe real activation cap |
|---|---:|---:|---:|---:|---:|
| 6,15,18,12,10 | 3 | 0, 1 | 6453, 5582 | 28420 | 228.9160 |
| 6,16,20,12,10 | 100 | 0, 2 | 168988, 161992 | 32708 | 57.2285 |
| 7,17,20,12,10 | 19 | 0, 2 | 31085, 31217 | 32160 | 57.4511 |
| 8,18,20,12,10 | 3 | 1, 2 | 5140, 5582 | 28420 | 57.5634 |
| 7,16,18,10,8 | 2 | 0, 1 | 3807, 3279 | 22061 | 3677.7695 |
| 7,18,18,12,10 | 2 | 1, 1 | 3654, 3279 | 24192 | 229.8066 |
| 8,20,20,12,10 | 5 | 2, 2 | 9142, 8614 | 30616 | 57.5634 |

Only nonunit scales are counted. There are 28672 possible locations per diagonal. The cap is rounded down to four decimal places and assumes the 2⁶² bound on the signed Down numerator. It certifies the integer accumulation under the row assumption. For h=8 at Gate total 18 the maximum certified Gate magnitude is 840562727. The maximum absolute Up bound is 2477619149, beyond signed int32. Keeping a wide virtual result is important even with short weights.

The relative Frobenius errors and exceptional coefficient counts concern matrices. They do not bound the accumulated effects on logits. Table population, the cost of private activations, task quality, runtime and the number of exceptional addresses remain to be tested on trajectories.
