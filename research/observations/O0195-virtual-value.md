---
id: O0195
from: [I0435, I0436, I0476, I0477, I0478, I0479, I0480, I0481, F2966, F3277, F3278, F3279, F3280, F3286, F3287, F3288, F3289, O0192, O0193, O0194, E03419, E03420, E03421, E03422, E03423]
keywords: [Qwen3-0.6B, common mass, value projection, fixed input, output error, virtual value, Q12, guarded pair, modular weight code]
---

# Keeping full value weights and a smaller mass nearly matches separate rounding at fixed inputs

At each layer of Qwen3-0.6B use the original p1001 Q10 entry states at all 1024 positions. Recompute [the hidden vector](../intents/I0471-small-norm.md) with the mass-five coefficient at u=32 in layers 0–22 and 16 in layers 23–27. Compute raw Q12 Q/K using [the fixed shifts](../intents/I0476-head-cells.md) from the registered heads. Use the g26 gains and Q8 phases. All treatments share these integer scores. The local reference uses continuous softmax at those scores and the original BF16 V/O matrices on the same Y in physical units. It has RMS 1149.16 in output code units. Results cover 29,360,128 output coordinates per treatment.

| [Arm](../../bench/akita-opening-chain/results/virtual-value/summary.csv) | Mass bits | Divisor | RMS error | V/O component | Mass component |
|---|---:|---:|---:|---:|---:|
| Separate Q12 V and O | 20 | 2³² | 7.168 | 7.094 | 0.973 |
| V prime multiplier 16 | 20 | J | 5.411 | 5.323 | 0.973 |
| V prime multiplier 4 | 20 | J | 3.565 | 3.426 | 0.973 |
| Virtual Q12 V and O | 16 or 17 | 2⁴⁰ | 7.166 | 7.091 | 1.004 |
| Virtual mass18 | 18 | 2⁴⁰ | 13.564 | 13.531 | 0.967 |
| Virtual mass20 | 20 | 2⁴⁰ | 26.533 | 26.504 | 0.973 |
| Virtual short12 | 12 | 2³² | 29.436 | 26.542 | 13.541 |
| Virtual short14 | 14 | 2³² | 53.301 | 53.179 | 3.155 |
| Virtual short16 | 16 | 2³² | 104.964 | 104.964 | 1.100 |
| Paired lattice d=2 | 14 | 2³² | 49.039 | 48.943 | 3.155 |
| Paired lattice d=4 | 14 | 2³² | 49.215 | 49.158 | 3.155 |

The two components insert an intermediate real-valued V/O output formed with the treatment's integer attention weights. RMS values need not add. J is 4294639621. See the [matrix scales and certified margins](../../bench/akita-opening-chain/results/virtual-value/registration.csv). The two Q12 outputs differ at 10,096,603 sites with an RMS difference of 0.889. The [guarded pair](../intents/I0480-guarded-pair.md) recovered all 14,680,064 virtual Q12 remainder pairs exactly, using 7 edge records. The minimum signed lift margin is 4,269,378,003,873,562,565. No independence assumption is used for those checks.

[Attention rows](../../bench/akita-opening-chain/results/virtual-value/weights.csv) had peak shifted address 117390. Mean total variation was 0.001049 at 16 bits and 0.000286 at 20 bits over all layers against softmax at the same integer scores. The [registered step test](../../bench/akita-opening-chain/results/virtual-value/tables.csv) passes for all six masses. This gives no guarantee on the maximum address in future traces.

The [frozen layer experiment](../../bench/akita-opening-chain/research/virtual-value/README.md) isolates value arithmetic. Nothing propagates to the next frozen input. The score approximation, end-to-end quality, cost of the joint proof and effects on acceptance of fixed responses remain open.
