---
id: I0704
from: [I0001, I0514, I0527, I0658, I0659, I0695, I0702, I0703, F0058, F3463, F3464, F4510, F5097, F5105, F5113, E03622, E03704, E05003, E05005]
keywords: [midpoint law, modular affine read, independent digits, diameter, full box, arithmetic progression, fixed lookup]
---

# Can the field alone evade the independent digit obstruction?

A full integer affine map on independent B-valued digits has span divisible by B−1 by [F3463](../Akita/PackedFeedback.lean). The [new ternary table](I0703-longer-corner.md) gives arbitrary residual widths on a large interval using one fixed function. What prevents free affine coefficients in the proof field from doing the same?

Try proving the obstruction for any map that preserves midpoints modulo an integer P. The range is the interval [0,d) and the two extremes must be attained. Assume 2(d−1)<P and require every point of the box to be valid. A hidden restriction on the addresses would change the problem. Identify which assumptions are actually used.

## Answer

The two extremal inputs can be moved to corners by a single midpoint each. In every coordinate choose the nearer endpoint, so its reflection through the extremal input is still in the box. Lifting a single congruence forces both endpoints to have the same value as the extremum. Interpolate between the two corners in B−1 steps. Each increment must be the same integer. [F5117](../Akita/MidpointBox.lean) needs no finiteness of the index type or primality of P.

With two full words and B ≤ d ≤ B², [F5121](../Akita/BoxPrice.lean) proves the condition sufficient too. Use one low and stride (d−B)/(B−1) on the other word. With B = 65536 and 109222 ≤ d ≤ 3340646626 the price is therefore zero exactly when 65535 divides d−1, and one otherwise. The upper bound uses the very same clipped quotient across all widths. [F5123 and F5124](../Akita/TernaryPrice.lean) give the pointwise and common minimum respectively, the latter for the I0695 band at P = 2⁶⁴−59.

This is a lower bound on extra functions for a scalar residual in the full independent box. It does not price a protocol, a restricted support, a relation mixing several inputs, or a representation that admits holes in its image. The treatment of the predecessor is a separate question.
