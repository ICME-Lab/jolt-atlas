---
id: O0091
from: [I0242, F1605, F1606, F1607, F1608, F1609, F1610, O0089, E02018]
keywords: [RoPE, inverse transpose, public table, signed rounding, integer trace, quotient, interpolation]
---

# The public inverse exists for every Maverick rotary pair

The [test](../../bench/akita-opening-chain/research/rotated-read/check.py) used the policy, scales and registration pin from [O0089](O0089-maverick-products.md). The official integer model checked the public table digests. The [results](../../bench/akita-opening-chain/results/rotated-read/check.log) cover 65,536 pairs. Their 2,013 different determinants range from 16,771,573 to 16,782,880. They are invertible modulo 2⁶⁴−59. Thirty-six layers apply the rotary tables and twelve simply multiply by 4,096. The query shifts range from 23 to 28 and the key shifts from 21 to 25.

With one synthetic head for each query and key projection in each layer, the reference rotation and signed shifts gave 12,582,912 individual coordinates. The remainders and wide quotients recovered the original products using the determinant in each pair. Both complete one-head contractions agreed with the original row and time projections, one in each rotation mode. Adjacent values around positive and negative ties also matched. The [proofs](../Akita/RotatedRead.lean) have [only standard Lean axioms](../../bench/akita-opening-chain/results/rotated-read/axioms.log).

The two public inverse coefficients occupy 1,048,576 bytes as base-field residues. At a non-Boolean point, interpolating the numerators and dividing by either the interpolated determinant or the squared norm of the interpolated pair produced an incorrect result. Interpolate the ratios formed at the Boolean positions.

For all 24 requests, the 7,247,757,312 raw Q/K products would occupy 57,982,058,496 bytes at eight bytes each. The 16-bit wide quotients and packed remainders would use 14,495,514,624 and 22,882,025,472 bytes. An already constrained quotient and remainder suffice for the product read without keeping another raw table. The saved storage depends on that choice of witnesses. This check does not measure a peak allocation or prove the actual inference trace.
