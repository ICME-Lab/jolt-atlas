---
id: I0674
from: [I0001, I0129, I0435, I0577, I0666, I0668, I0673, F4560, F4569, F4570, F4571, F4619, F4621, E04754, E04757, E04761]
keywords: [accumulator-safe rounding, signed activations, column origin, arbitrary reduction order, clipping, integer intervals, tile constraints]
---

# Can the quantizer choose both the weights and a safe accumulator origin?

Fix independent integer intervals [Aᵢ,Bᵢ] for one column. These can come from [directed rounding](I0668-weight-boxes.md) after deciding an offset residue, or a fixed column when A=B. Store signed codes wᵢ−c. Recover the full sum by adding c Σxᵢ once. For the [mass constraint](I0435-common-mass.md) this correction is public. For a general signed input the sum must itself be known or paid for.

One test specifies a signed input x, tile s and upper budget H. It requires Σᵣ xᵢ(wᵢ−c)≤H for every subset r of s, as when every reduction order is admitted. A lower bound −L uses the negated row and budget L. Allow any family of such tests, including intermediate tiles and a final accumulator with a different width. Test whether one c and one vector w work for every row and tile. Include storage bounds containing zero.

The [AXE study](https://arxiv.org/pdf/2409.17092#page=6) motivates co-design with hardware limits. We ask what an independent rounding interval permits, under a specified input family. The [sharp capped bounds](I0673-capped-mass.md) cover one useful input family. Verifying an affine correction, a rounding rule and the mapping to registers remains separate.

## Result

[F4622–F4627](../Akita/SafeOrigin.lean) give the following exact test. For every (x,s,H) and r⊆s require

    Σᵣ min(xᵢ Aᵢ, xᵢ Bᵢ) − c Σᵣ xᵢ ≤ H.

These are all linear inequalities in c. Positive, negative and zero sums are all allowed. Intersect with Aᵢ−b≤c≤Bᵢ−l if storage is restricted to [l,b] with l≤0≤b (F4628). Every integer between two feasible origins is feasible, even if x can have mixed signs. For each feasible c take

    wᵢ = max(Aᵢ, min(Bᵢ, c)),    zᵢ = wᵢ−c.

For any signed row the sum of positive parts over s equals the largest sum over its subsets. Clipping this way attains the smallest possible positive part of each product simultaneously. The same z works for every test. In particular the quantizer does not see x before choosing coefficients.

F4629 and F4630 specialize to the full nonnegative capped simplex. For universal two-sided bounds [−L,H] on every partial sum choose one integer threshold for each sign in [F4621](../Akita/CappedMass.lean). The two input columns to that test are

    zᵢ⁺ = max(Aᵢ−c,0),    (−zᵢ)⁺ = max(c−Bᵢ,0).

Thus even with heterogeneous caps, one origin and two threshold witnesses plus a linear pass over the column suffice for the whole family. To certify a tile, mask the two columns outside it. One pair of witnesses per tile works with a common c.

For a fixed summation order the necessity of checking every subset is lost. With x=(1,1), intervals [0,2] and [−2,−2], c=0 and permitted values [0,2], the order from left to right accepts (2,−2) while the clipped (0,−2) fails. Also a coefficient box does not encode exact rounded outputs on several inputs. Both applications require their own assumptions.
