---
id: I0356
from: [I0001, I0144, I0150, I0180, I0183, I0264, I0266, I0268, I0345, I0347, I0349, I0353, I0355, F0648, F0652, F0704, F1723, F1755, F2313, F2426, F2436, F2462, F2472, E02618, E02634]
keywords: [two scalar products, nearest division, row parity, rounding, short word, virtual slacks, Akita]
---

# How strong is the ordinary product competitor?

Use the [original scalar slacks](I0150-shared-attention.md) H=2N+Z−2Zo and J=2Z−1−H. Bind a single field element ε per row and check it is Boolean. Test two virtual keys per channel against a common range [0,M).

    2x + ε = H
    x + y + 1 = Z.

Equivalently 2y=J−(1−ε). For M≥2 and 2M≤p, testing ε and 1−ε on the same interval is sufficient. A separate two-key table, a quadratic row constraint or another existing bit check can be cheaper. The prover must use the same ε in all equations. An unchecked ε=−2 can shift the correct output of the row with N=0 and Z=2 from zero to one.

## Exact implication and capacity

[F2473–F2476](../Akita/ParityPair.lean) assume 0<Z≤2²², |N|≤2⁴⁷, |o|≤2²³, M≤2²² and characteristic at least 2⁵⁰. Both equations lift to integers. Then ε is forced to equal Z mod 2. The inequalities are equivalent to 0≤N+floor(Z/2)−Zo<Z, so ties are handled as specified even for negative values. These backward implications do not assume Z≤M. That extra condition suffices for completeness because both correct keys are below Z. An actual trace needs just M>max(x,y). A smaller branch must test its own membership and provide a larger fallback.

At a normalized projected channel vector b and row coefficients α,β on 2x,2y, [F2477](../Akita/ParityPair.lean) obtains

    Σⱼ Eⱼ [2(α−β)(V′ⱼ−o′) + α+β] − (α−β)ε − 2β.

The original query-key reduction remains. The value and output terms are linear under the same public-mask conditions as [I0349](I0349-power-terminal.md).

## What to compare

The alternatives use different resources. [Power comparisons](I0346-power-lookup.md) need one weighted occurrence per channel, late field data and row powers. The present method needs two ordinary scalar occurrences, one Boolean source per row and counts. Price both the [exact radix histogram](I0353-radix-product.md) and the [fixed list for membership](I0355-anchor-product.md). Compare all three against the [stride method](I0268-interval-stride.md) with one high word per channel and a much smaller dictionary. The earlier Q10 [carry correction](I0183-slack-carries.md) already omits most high words on the retained data.
