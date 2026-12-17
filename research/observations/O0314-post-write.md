---
id: O0314
from: [I0554, I0555, I0557, I0609, F3745, F4111, F4112, F4113, F4114, F4115, F4116, F4117, F4118, F4119, F4120, F4121, F4122, O0256, O0257, O0259, O0313, E04303, E04304, E04305, E04306, E04307, E04308, E04309]
keywords: [Gated DeltaNet, Qwen3.5-0.8B, Qwen4-35B-A3B, prime clock, post-write read, direction error, normalization]
---

# Removing query rounding mostly helps the weak synthetic reads

A sequential text head reads its newly updated state. For the [fixed drives](../../bench/akita-opening-chain/research/qwen35-transfer/query.py) use the tight clock of O0259 for 4096 positions, 128 channels, 4 clocks, 8 patterns and gains 8 and 16. All 64 hashes of the earlier U,Y pairs matched. Only the read changes. The floating reference shares the window, clock and input gate schedule. The comparison includes its real unit directions and real feedback. There are no trained weights, tokens or measured proof times here.

## Units matter

Let L be the integer query on the updated state. Compare it to q·RN(L/q) at q = 8380861, holding M = 65536s and the gain g fixed. Both arms then use the same ladder with A = 128·2048². With V codes in Q10 and the query factor 1/√128, normalize the raw numerator with E = RN((128·1024gM/1000)²). The continuous comparator for w = L/(gM) is √128 w / √(‖w‖² + 131.072²). O0259 used a different stabilizer in the synthetic angular control. Its historical angular scores are not comparable.

Under the [live energy and query assumptions](../Akita/DirectQuery.lean) a raw read has |Lᵢ| < 2⁵¹ and passes by d = 2³⁶. Even a zero read fails at the base point. The [upper digits](../Akita/JointRemainder.lean) permit a table of 8192 labels indexed by y and a second digit z, with both row-dependent caps. The earlier 65536-entry joint table handled an intermediate rounded query with the innovation. Comparing the full cost requires the additional checks for the norm and both digit intervals. No claim that a smaller table implies a faster proof follows.

## Fixed-drive results

Across [262144 reads per arm](../../bench/akita-opening-chain/results/qwen35-transfer/query.csv), raw inputs were all zero in 128 rows and reconstructed inputs in 32928. The final codes differed in 9741843 of 33554432 coordinates. The direct arm used exponents 4–14, advanced to the second candidate 242 times and reached at most 33 changed predecessor coordinates. The reconstructed arm reached 72. A cap of 64 would already discard valid rows of this control. Worst per-row RMS to each arm's own continuous target was below 0.000244024, within F4121's 0.000305176 allowance.

Each [pooled RMS](../../bench/akita-opening-chain/results/qwen35-transfer/query-summary.csv) uses all four clocks. Read error compares the delivered Q11 code to the continuous normalized raw read on the approximate state. Total error compares it to the normalized floating replay. Both are in normalized units before gain and SiLU.

| Pattern and gain | Reconstructed read | Direct read | Reconstructed total | Direct total |
|---|---:|---:|---:|---:|
| Independent 8 | 0.00039920 | 0.00014140 | 0.046459 | 0.046457 |
| Aligned 8 | 0.00015604 | 0.00014148 | 0.018195 | 0.018195 |
| Varied 8 | 0.00016629 | 0.00014142 | 0.00016950 | 0.00014521 |
| Weak 8 | 0.00093436 | 0.00012624 | 0.038334 | 0.037851 |
| Weak 16 | 0.00063659 | 0.00015575 | 0.018832 | 0.018358 |
| Tiny 16 | 0.00048495 | 0.00015228 | 0.018832 | 0.018826 |

The weak and tiny patterns repeatedly write ±1 codes to a shared direction. Independent and aligned dense drives show a much larger discrepancy upstream of final read rounding. A useful next control separates query-direction error from key and innovation errors at the very same state. The full decoder will feed changed outputs to other layers, invalidating the fixed-drive assumption. See the [commands and metric definitions](../../bench/akita-opening-chain/research/qwen35-transfer/README.md).
