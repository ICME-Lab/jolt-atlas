---
id: I0718
from: [I0001, I0317, I0318, I0504, I0516, I0658, I0714, I0716, F2253, F2254, F2255, F3471, F3473, F5153, F5378, F5386, F5388, O0358, O0372, E05132, E05133, E05134, E05135, E05136]
keywords: [Walsh characters, adaptive sign, energy balancing, short projections, deterministic completeness, mask selection]
---

# Can a logarithmic sign choice replace the absolute-mass constraint?

The [direct guarantee](I0714-loose-directions.md) for every choice of support bits uses the sum of absolute values of all honest directions. A small family of signs selected after seeing the masks might exploit the much smaller squared mass while retaining perfect completeness.

Reuse [F2255](../Akita/WalshDistance.lean) to control the joint energy of all slots. Compare averaging over all signs and a constructive sequence of common binary folds. Keep the parity correction fixed independently of the later choice. For a malformed position account for every allowed sign choice in the support count, including selection after seeing the row weights. Determine which cost terms must increase and whether the resulting read remains practical.
