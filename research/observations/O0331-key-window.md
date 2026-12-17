---
id: O0331
from: [I0423, I0424, I0557, I0612, I0623, O0259, O0318, F4253, F4254, F4255, F4256, F4257, F4258, F4259, F4260, F4261, F4262, E04450, E04451, E04453, E04456, E04457, E04459]
keywords: [Gated DeltaNet, innovation, key radius, exponent window, synthetic drive, deletion error, recurrent proof, query radius]
---

# A shorter clock can reduce error when key rounding dominates

Use [the four archived clocks](O0318-query-radius.md) and eight synthetic 4,096-step drives. Keep gate j, the retuned h and p, gain, V and query normalization rule fixed in each comparison. The first [controls](../../bench/akita-opening-chain/research/qwen35-transfer/key_window.py) reproduce all 64 historical innovation and read hashes at R=128. For the actual sweep take R=896, g=8 or 16 and S in {1,2,4}. Set the exponent lifetime W to 9, 7 or 5 respectively. At W below nine compare held directions (S times the earlier integer), a finer key at radius S h with a held query, then a finer query at radius S R. The recurrence still sees every drive.

Compare with a floating state without expiration at the same quantized gates and clock. Normalize reads to Q11 units divided by 2048 before learned scaling and SiLU. The [pooled values](../../bench/akita-opening-chain/results/qwen35-transfer/key-window-summary.csv) below are RMS across four clocks at gain eight. The first three columns use the finest tested directions for each W. The last two measure only the discrepancy between the floating finite and unexpired recurrences. These terms need not add in quadrature.

| Drive | W=9 | W=7 | W=5 | Expiration at 7 | Expiration at 5 |
|---|---:|---:|---:|---:|---:|
| Independent | 0.029604 | 0.015466 | 0.023663 | 0.005634 | 0.022613 |
| Aligned | 0.010191 | 0.005327 | 0.006941 | 0.001558 | 0.006452 |
| Low gates | 0.034845 | 0.017485 | 0.010402 | 0.001441 | 0.005796 |
| Varied coordinate | 0.001260 | 0.003625 | 0.017679 | 0.003622 | 0.017678 |
| Half coordinate | 0.000182 | 0.000481 | 0.001821 | 0.000459 | 0.001815 |
| Weak | 0.037851 | 0.037850 | 0.037848 | 0.000023 | 0.000092 |

At W=7 on independent inputs the held directions give 0.030099, worse than W=9. In the slow clock no time expires and the dense errors fall from 0.023369 through 0.011742 to 0.005866. The jump clock retains only one step in each variant, and the same direction change still helps. In the unit clock, W=5 hurts on independent inputs. The direction gain depends on the trajectory.

The [448 rows](../../bench/akita-opening-chain/results/qwen35-transfer/key-window.csv) include a largest absolute key code of 992 and query code of 3,584, maximum absolute U of 267,161 and a largest read band of 17. Full 128-coordinate jumps still occur. The floating replay removes expired contributions at their original insertion scale of 512. The integer bank uses 2ᵂ. Both use the same lifetime. Five sampled reads in each floating replay agree with the direct sum at absolute tolerance 10⁻⁸ and relative tolerance 10⁻⁹. The integer replay checks exact shifts and sampled direct columns.

The [key-window lemmas](../Akita/KeyWindow.lean) concern the interpreted recurrence with specified exposure, weak products and clock bounds. A wider key or query raises costs elsewhere. There is no measured GPU saving or downstream quality guarantee here. The clocks are synthetic controls based on prior Qwen4 and Qwen3.5-9B settings. Trained Qwen3.5-0.8B drives require a separate experiment.
