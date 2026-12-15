---
id: O0124
from: [I0320, F2243, F2252, F2268, F2271, O0120, E02519, E02520, E02521]
keywords: [Walsh transform, short projection, systematic padding, digit count, signed coefficients, Qwen3, Maverick, integer estimate]
---

# Dividing the transform helps large projections and can enlarge the message

[The finite comparison](../../bench/akita-opening-chain/research/walsh-rates/README.md) uses the [two matrix families](../../bench/akita-opening-chain/results/orbit-prices/inputs.csv) from O0120. Contract once per layer with a common separable mask, using the specified orientation. Use S=128, a fixed-error price of at most 2⁻¹²⁹ and an honest union budget of 2⁻¹³⁶ for at most 2⁴⁰ coefficients. The [return counts](../../bench/akita-opening-chain/results/walsh-rates/returns.csv) require 82 surviving steps. Separate [padding checks](../../bench/akita-opening-chain/results/walsh-rates/padding.csv) exercise the integral transform.

These [selected rows](../../bench/akita-opening-chain/results/walsh-rates/shapes.csv) minimize unit counts in their respective families with a rectangular final block. Each unit is a shifted addition, one butterfly output or one exact division, per scalar lane and untouched index. The bytes sum the explicit readings and all projected signed words over the specified layers. The last column then omits known zero readings of the selected divided layout. No timing is inferred.

| Family and projected axis | k | Direct units | Raw units | Divided units | Planes direct → divided | Direct bytes | Divided bytes, trimmed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q10 gate/up, columns | 8 | 496 | 496 | 832 | 2 → 2 | 88,539,136 | 88,596,480 |
| Q10 gate/up, rows | 48 | 2,976 | 2,880 | 2,304 | 2 → 2 | 17,432,576 | 17,833,984 |
| Routed gate/up, rows | 128 | 11,904 | 7,296 | 7,680 | 3 → 2 | 12,085,886,976 | 8,063,926,272 |
| Routed gate/up, columns | 5,120 | 634,880 | 614,400 | 301,056 | 4 → 3 | 654,311,424 | 643,104,768 |
| Routed down, columns | 8,192 | 1,269,760 | 1,105,920 | 552,960 | 5 → 4 | 559,939,584 | 569,180,160 |

For k=5120 the divided plan has b=512,d=16,382 free positions and r=s=2. One of 14 blocks is incomplete. Its 228 zero free positions save 11,206,656 bytes in 24 layers. Before trimming, all savings on projected words go into extra readings. The raw plan uses six planes. For k=8192 the divided unit-count choice needs four planes. A three-plane alternative grows the rectangular byte sum to 748,683,264.

[The box sweep](../../bench/akita-opening-chain/results/walsh-rates/bounds.csv) holds k and the scalar bound separate. All 339 published rows passed an [independent directed-rounding check](../../bench/akita-opening-chain/research/walsh-rates/verify.py). Rows cover the stated parameter grid and sufficient inequalities. Rejected tilts do not exclude better analyses or codes. A common mask, the orientation and keeping every layer are conditions of the model. No proof of a complete transcript, physical speedup or overall memory saving follows.
