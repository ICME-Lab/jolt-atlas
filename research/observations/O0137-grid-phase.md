---
id: O0137
from: [I0160, I0406, I0412, I0413, F2742, F2744, F2745, F2746, F2747, F2748, F2749, E00387, E00399, E02844, E02846, E02849, E02851, E02853, E02855]
keywords: [Qwen3-0.6B, rotary embedding, QK normalization, joint quantization, Frobenius error, signed range, remainder digits]
---

# Fitting a shared phase table and all Q/K gains

At each of 64 frequencies, group both halves of the query and key gains for all 28 layers. Fit their products with a single 4096-position table of sines and cosines, shared between both halves, both roles and all layers. Use the integer objective and output cap in [I0413](../intents/I0413-grid-sweep.md). [Reproduction](../../bench/akita-opening-chain/research/grid-phase/README.md) describes the checkpoint, search and exact arithmetic. All 256 small exhaustive comparisons passed. For each joint precision there were 58,432,603 distinct positive crossings over all 64 lists. At ten bits the prefix bound left 25,474,368 candidates for evaluation after the seed.

| Scheme | Joint bits | Relative coefficient error | Peak gain code | Peak phase code | Four-bit remainder digits |
|---|---:|---:|---:|---:|---:|
| Joint | 6 | 0.028472 | 2176 | 26 | 1,724,747,200 |
| Separate Q6/Q4 | 10 | 0.020371 | 6176 | 16 | 2,005,236,160 |
| Separate Q5/Q5 | 10 | 0.011182 | 3088 | 32 | 2,023,434,096 |
| Joint | 10 | 0.007531 | 9536 | 96 | 2,070,668,536 |
| Separate Q10/Q4 | 14 | 0.020263 | 98816 | 16 | 2,161,613,616 |
| Separate Q7/Q7 | 14 | 0.002875 | 12352 | 128 | 2,396,355,408 |
| Joint | 14 | 0.002884 | 12435 | 127 | 2,453,268,832 |

[Totals](../../bench/akita-opening-chain/results/grid-phase/coefficients.csv) use the relative Frobenius norm against the specified BF16 × Q20 coefficient array. The remainder count weights the gain pairs by their actual 16 query and 8 key heads after removing common powers of two. The [per-frequency table](../../bench/akita-opening-chain/results/grid-phase/frequencies.csv) includes bounds and exact squared errors. All resulting output bounds are below 1.59 million assuming the signed input and reciprocal bounds. This covers the local rotation and does not bound every projection in the network.

The ten-bit joint grid removes 90,945,080 digits (4.21%) compared with separately rounded Q10/Q4 in the same fused arithmetic. The latter exceeds the signed 16-bit gain cap. Relative to Q5/Q5 at the same joint precision the optimized grid has smaller error and costs 47,234,440 extra digits. The objective does not minimize divisibility costs. Q7/Q7 has smaller error than the fourteen-bit fit and uses a phase code of magnitude 128, excluded from the symmetric box. None of these comparisons assumes that coefficients must be committed at the smallest possible signed width.

These counts use a single round after rotation and normalization. The earlier two-round runner provides a distinct control. The coefficient norm weights every layer, role, half and position equally. It cannot stand in for a prompt distribution, quality measurement, binding of the gain conversion, table lookup or full proof cost.
