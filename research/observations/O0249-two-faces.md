---
id: O0249
from: [I0001, I0432, I0436, I0443, I0481, I0523, I0532, I0533, I0534, I0535, I0539, F3618, F3619, F3620, O0242, O0244, O0245, E03793, E03795, E03800, E03807]
keywords: [Qwen3-0.6B, signed digits, two faces, mixed term, virtual FFN, value projection, attention mass, carry, quantization, relative norm]
---

# The step with lower error depended on which matrix received it

Use all 1024 frozen p1001 positions at each of 28 layers, as in the [FFN](O0242-level-ffn.md) and [attention](O0244-level-value.md) controls. Each configuration produced 29360128 output coordinates. Normalize at h=8. The reference for the FFN keeps the folded Gate at exponent 18 and real SiLU on that address, with zero and identity tails. The attention reference uses the shaped Q/K scores and real causal softmax. Use real folded Up or V and original Down or O in the respective references. Measure the Euclidean norm of each update error divided by the norm of that reference update. Pool by summing the squared norms across layers before division and square root.

## Two signed matrix entries

Write the common multiplier per Q10 unit as 2ᴱ with E=2u+m−2. Both matrices start at exponent u. Round the two matrices on grids u+s and u+t respectively, then write each fine integer as 2ˢa+b or 2ᵗc+d. Use the [four terms](../intents/I0539-two-faces.md) with separately rounded labels at exponents m, m−s, m−t and m−s−t. Retain the integer diagonal at each attention resolution. Use one common threshold on each row at exponent m.

The table compares pooled relative errors in percent. Three is the earlier two-step refinement of three bits each. Where available it shares both finest grids with the six-bit correction. Columns 4, 5 and 6 use equal one-step widths. Omit drops just the mixed term at 6. Byte uses the mixed term and chooses the carry so that a and a+b, and similarly c and c+d, fit in signed bytes after one common offset. Worst is the largest layer-relative percent for Byte. Offsets counts nonzero offsets across both matrices. Changed counts changed coarse entries. A dash indicates no matched prior row.

| Role | E | u | m | Three | 4 | 5 | 6 | Omit | Byte | Worst | Offsets | Changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ffn | 24 | 8 | 10 | 0.0582 | 0.2455 | 0.1216 | 0.0800 | 0.0866 | 0.0800 | 0.7832 | 8149 | 3027 |
| ffn | 26 | 9 | 10 | 0.0291 | 0.1184 | 0.0570 | 0.0392 | 0.0400 | 0.0392 | 0.3721 | 177466 | 130496 |
| ffn | 28 | 9 | 12 | 0.0237 | 0.1172 | 0.0532 | 0.0245 | 0.0264 | 0.0245 | 0.1314 | 177466 | 130496 |
| ffn | 30 | 10 | 12 | — | 0.0531 | 0.0234 | 0.0113 | 0.0115 | 0.0113 | 0.0612 | 3149882 | 1125854 |
| ffn | 32 | 11 | 12 | — | 0.0234 | 0.0108 | 0.0060 | 0.0061 | 0.0060 | 0.0391 | 16315525 | 3929285 |
| vo | 24 | 6 | 14 | 1.5610 | 2.0137 | 2.6411 | 3.8907 | 4.1931 | 3.8907 | 18.9939 | 22057 | 8237 |
| vo | 26 | 7 | 14 | 0.6807 | 1.0366 | 1.3268 | 1.9423 | 1.9940 | 1.9423 | 10.2948 | 133908 | 44176 |
| vo | 28 | 8 | 14 | 0.3960 | 0.5671 | 0.7002 | 1.0008 | 1.0087 | 1.0008 | 5.3614 | 741510 | 197077 |
| vo | 28 | 7 | 16 | 0.4224 | 0.7096 | 0.5432 | 0.7916 | 0.9105 | 0.7914 | 4.1277 | 133908 | 44176 |
| vo | 30 | 8 | 16 | 0.1808 | 0.3598 | 0.2720 | 0.3998 | 0.4184 | 0.3998 | 1.6529 | 741510 | 197077 |
| vo | 32 | 9 | 16 | 0.1111 | 0.1833 | 0.1548 | 0.2169 | 0.2194 | 0.2170 | 0.7431 | 2528198 | 450054 |

At E=28 on FFN, s=4,t=6 gave 0.0366% and s=6,t=4 gave 0.1139%. On V/O with m=14 those choices gave 0.9975% and 0.5727%. At a fixed s=t=6 the term on the coarsest label reduced the pooled error relative to Omit on each tested grid. A larger step did not consistently lower the error on attention. It makes the finest weight more accurate but lowers the label resolution on its correction. Different steps also change the opening coordinates and the carry distribution.

## Bounds and costs

The largest Byte increments had magnitudes 62 and 32. At FFN E=28 the Byte rule reduced six-byte side records from 273083 to 177466, thus saving 573702 bytes at the proposed coding. Its pooled relative error changed from 0.000244649 to 0.000244656. At E=32 each tested FFN rule has one output whose sufficient direct bound exceeds the single-field budget. This says nothing by itself about actual overflow. All other tested FFN and attention bounds passed.

The finest gap reached 117097. At m=14, s=t=6 the exponent-two attention label gave negative diagonals on 890 of 458752 rows. Minimum diagonal was −2 and maximum row L1 mass was 8. The largest exponent-14 mass was 16384 and none of the fine rows had a negative diagonal. These checks preserve the signed row convention.

[Procedure](../../bench/akita-opening-chain/research/two-faces/README.md), [all settings](../../bench/akita-opening-chain/results/two-faces/summary.csv), [FFN](../../bench/akita-opening-chain/results/two-faces/ffn.csv), [V/O](../../bench/akita-opening-chain/results/two-faces/vo.csv), [signed rows](../../bench/akita-opening-chain/results/two-faces/weights.csv) and [grid tests](../../bench/akita-opening-chain/results/two-faces/checks.csv). These are local update errors on fixed states. This experiment measures neither propagation into token scores nor proof time.
