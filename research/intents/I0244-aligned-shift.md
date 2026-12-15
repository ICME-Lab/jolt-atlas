---
id: I0244
from: [I0001, I0115, I0144, I0148, I0159, I0174, I0242, I0243, F1608, F1609, O0091, E02020]
keywords: [aligned shift, scaled remainder, virtual lookup, clamp, signed quotient, integer lifting, Maverick, common table]
---

# Can all shifted products use just one low table and one high table?

The [Maverick digit forms](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L601-L614) lift short shifts. The [measured shift ranges](../../bench/akita-opening-chain/results/virtual-low/sites.csv) have a gap. Every projection outside Q/K has k ≤ 17. Every Q/K projection has 21 ≤ k ≤ 28. Before splitting, lift the whole rounded numerator to the upper endpoint of its family. Let Z be the raw product, including rotary mixing for Q and K. For signed y put

    D = 2^(m−k) (Z + 2^(k−1)) − 2^m y.

Use m = 17 outside Q/K, m = 28 inside. Then y is the quotient exactly when 0 ≤ D < 2^m. Outside Q/K check this directly with a 17-bit range table. Inside, commit one H and check H in [0,2¹¹) and D − 2¹⁷ H in [0,2¹⁷). Extending an integer first avoids assuming an independently supplied high part is divisible by a scale factor. Bound the largest possible discrepancy with the actual allowed residual increments before lifting equality from the field. Price larger low tables and fewer committed bits.

## Combining the high part with the clamp

For Q/K, y has no other use than the range test and q = clamp(y,2047). An alternative with b low bits is to fix G = 2^(28−b)y + H and check

    0 ≤ 2^(28−k) (Z + 2^(k−1)) − 2^b G < 2^b.

Require (G,q) in one public table with G from −32768·2^(28−b) through 32640·2^(28−b)−1 and q the clamped floor of G divided by 2^(28−b). Encode G using short coefficients for Akita and evaluate it linearly. This would eliminate a separate high test while retaining both signs of the wide range. Compare padded rows, count commitments, number of live range occurrences and shift coefficients. Charge a lookup argument for both the pair and the virtual low word. Recovering q at a point still needs an authenticated source. Avoid assuming the public table is free just because its formula is simple.
