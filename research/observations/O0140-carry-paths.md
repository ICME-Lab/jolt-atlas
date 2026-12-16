---
id: O0140
from: [I0392, I0396, I0397, I0399, I0400, I0401, I0406, I0415, I0416, F2769, F2771, F2773, F2776, F2780, F2781, F2782, E02867, E02869, E02872, E02873, E02875, E02878, E02879, E02880]
keywords: [Gated DeltaNet, state quantization, residual feedback, orthogonal key, weak gate, alternating sign, synthetic test]
---

# Reusing the preceding scalar can help or hurt

[Setup](../../bench/akita-opening-chain/research/carry-paths/README.md) compares six integer policies on 23 constructed paths of length 4096, each with one value coordinate and 128 key coordinates. No write expires. The reference updates in double precision using identical inputs, keys, gate and clock. Values below are peak state distances in value-code units. Floor and midpoint reuse the previous residual without a sign change. Sign transports it with the polarity of the key dot product. Project is the best discrete one-step coefficient in [I0416](../intents/I0416-carry-alignment.md).

| Key path | Value | Gate | Plain | Floor | Midpoint | Sign | Project |
|---|---:|---:|---:|---:|---:|---:|---:|
| Repeated unit | 127 | 1/256 | 127.00 | 0.560 | 0.560 | 0.560 | 0.500 |
| Alternating sign | 128 | 1/256 | 0.750 | 127.762 | 127.762 | 0.500 | 0.500 |
| Alternating sign | alternating ±127 | 1/256 | 127.00 | 127.00 | 127.00 | 0.560 | 0.500 |
| Alternating orthogonal | 128 | 1/256 | 179.545 | 10.232 | 10.232 | 10.232 | 179.545 |
| Alternating orthogonal | alternating ±127 | 1/256 | 179.546 | 179.546 | 179.546 | 179.546 | 179.546 |
| Independent directions | varying | 1/2 | 4.124 | 5.921 | 5.921 | 5.979 | 4.157 |

Two effects can be checked directly. With a unit key and constant 127, nearest rounding of 127/256 is zero and induction keeps every plain write zero. With alternating keys and value 128, blind floor feedback resonates. Start each pair with state j and residual j/256 in the integer base direction. The positive step adds one at the half tie and leaves −1/2. The negative step rounds (j+1)/256 to zero for j≤126. It leaves state j+1 and residual (j+1)/256. Thus the state reaches 127 after 254 steps. These fractions lie on the retained grid. The [checkpoint](../../bench/akita-opening-chain/results/carry-paths/checkpoints.csv) at that step reads −127 along the negative key.

The transport identity discrepancy stayed below 6.3·10⁻¹⁴ and the bound held numerically in all [cases](../../bench/akita-opening-chain/results/carry-paths/results.csv). The local optimum selects zero for orthogonal keys. It cannot exploit a repetition two steps later. A policy that reduces weak-gate error without relying on neighboring key geometry is worth testing. These examples do not estimate the frequency of any pattern in either Qwen checkpoint.
