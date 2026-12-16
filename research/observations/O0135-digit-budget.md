---
id: O0135
from: [I0053, I0111, I0306, I0308, I0310, I0311, I0406, I0408, I0409, F2156, F2188, F2726, F2730, O0123, E02824, E02825, E02826, E02827, E02828, E02829, E02832]
keywords: [Qwen3-0.6B, Akita, signed mass, BF16, mixed precision, fixed point, variable permutation, weight quantization]
---

# Selecting the mask axes admits every original Q10 weight and a higher precision grid

Use the [local BF16 checkpoint and three calculations](../../bench/akita-opening-chain/research/digit-budget/README.md). Costs are conditional on an isolated evaluation at one common point. The proof of an integer computation and the quality of that computation are different questions.

## How expensive is the coefficient cap in the original row order?

The [contiguous groups](../../bench/akita-opening-chain/results/digit-budget/summary.csv) cover 440401920 entries of the seven projections in 28 layers. Each target is the original BF16 value scaled by 2^q. For radix 24 spend up to 2730 signed units of sizes 1,24,576 per group. For radix 20 use up to 3276 units of sizes 1,20. With q = 10 the unrestricted RMSE in the original weight units is 0.000289133.

| q | Radix | Width | Groups with extra error | Weights with extra error | RMSE | Worst error in grid units |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 24 | 256 | 24 | 3900 | 0.000289155 | 3 |
| 12 | 24 | 256 | 154453 | 18354595 | 0.000091527 | 7 |
| 10 | 24 | 512 | 858486 | 415722267 | 0.001587137 | 28.5 |
| 10 | 20 | 512 | 76004 | 10554797 | 0.000388639 | 144 |
| 12 | 20 | 256 | 31060 | 5643957 | 0.000700636 | 1180 |

With width 256 and radix 24, Q10 changes 4283 codes, 383 at equal distance. Counting strict increases separates a deterministic change in arithmetic from the distortion objective. A small error averaged across weights can hide large changes at a few layers.

## Use the same mask across different tiles

For a polynomial evaluated at a common multilinear point, the equality coefficient is a product over coordinates. Move any fixed subset of coordinates into the public multiplier and reorder the remaining ones accordingly. This does not alter a single coefficient of the original model. Earlier reads with different right vectors have their own obligations.

The [full shape](../../bench/akita-opening-chain/results/digit-budget/axes.csv) includes the tied head and padding. Use a centered base-field representative in fourteen radix-24 places with digits −12 to 11. At a group with signed digit masses P and N for the positive and negative contributions, the full independent interval gives the peak 11(P+N)+max(P,N). All places overlap at some degree and deleting terms cannot increase this bound. Compare against the symmetric envelope 12(P+N).

| Projection grid | Mask bits in the 24-bit address | Symmetric peak | Interval peak | Interval failures out of 2359296 |
|---|---|---:|---:|---:|
| Q10 | 0–7 | 38892 | 37345 | 19 |
| Q10 | 10,21,22,23,0,1,2,3 | 25296 | 24369 | 0 |
| Q11 | 10,21,22,23,0,5,11,16 | 28476 | 27385 | 0 |
| Q12 | 10,21,22,23,8,9,19,20 | 35448 | 34153 | 86 |
| Q12 with gate at Q10 | 10,21,22,23,8,9,19,20 | 33228 | 31876 | 0 |

The Q10 row preserves the exact historical model. The mixed row converts the other six projection types directly from BF16 at Q12. It keeps the gate at Q10, so the compact fused Q4 gate still discards 16 bits. The other six projections discard 12 bits instead of ten. Either occupies three four-bit digits under the same local convention. The symmetric test would have rejected 14 groups on this mixed row. Other bounds, unrounded products and the compatibility of reads at different precisions still require checking.

## A smaller source does not settle the comparison

Reprice [both catalogs](../../bench/akita-opening-chain/results/digit-budget/cost.csv) as in [O0123](O0123-model-mask.md). The direct signed widths 12 through 14 have identical first and recursive counts here. For m = 256 with both bases pinned at 16, product and padded registration take 150994944 and 301989888 bytes. Direct i16 takes 1207959552 bytes. Initial witness entries fall from 31537536 to 29104384. Recursive entries increase from 6506368 to 9126656. The estimated packet rises from 79343 to 2222606 bytes including 2064384 disclosed image bytes. At width 512 the best first count tested rises to 32274688 even though the product source halves.

The [previous estimate](O0123-model-mask.md) used a uniform box over all possible weights. These results exploit the actual quantized distribution. Neither comparison measures end-to-end proving or verifies security of a composed protocol. The full cost of deriving, binding and reusing the model image, including any reconstruction by the verifier, remains relevant.
