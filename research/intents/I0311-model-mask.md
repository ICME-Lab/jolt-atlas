---
id: I0311
from: [I0053, I0230, I0303, I0306, I0309, I0310, F2155, F2188, F2191, O0099, O0122, E02476]
keywords: [shared feature, model terminal, radix axis, signed product, Akita, registration, common point, image disclosure]
---

# When does the shared feature action reduce a whole model opening?

Use the [common factor](I0310-common-columns.md) only once the final feature point is known. Consider N signed weights, including physical padding. Split a common set of log₂ m bits off each of the original polynomials. Encode the public m-vector in two centered base-field components. Use the [digit axis](I0306-digit-axis.md) to accommodate the public multiplier without enlarging the range of the Akita input. Explicitly charge for both components and the single shared registration.

Let b be odd, c=(b−1)/2, d and e be the respective digit counts for weights and a centered field component, R the least power of two at least d+e−1. Let L be the largest sum of absolute digits of any allowed weight. A fixed coefficient of a single product uses each weight digit at most once. The test mcL ≤ 32767 suffices for a signed 16-bit response before any data-dependent splitting. It need not be necessary. Minimize R then de then b separately for each m. This orders candidates by physical source length and naive pair count. It does not minimize the eventual proof cost.

Use one aligned product per original polynomial and component, with radix evaluation represented by the fixed point in F2188. For image rank h, block width P and ring size D divisible by R, this costs

    product bytes       4NR/m
    registration bytes  8NhR/P
    image disclosure    16NhR/(Pm).

Round up the row dimension of the registration separately. The registration must be authenticated even if disclosure of the product images lets the recipient derive an ordinary commitment. Check the two catalogs independently. Compare the result to an isolated unmodified model opening and account for the arithmetic of constructing a product after the common point becomes available.

Two issues can disqualify the method even when the sources shrink. The reduction to a public image-table evaluation can cost more than the saved work. Also the original model evaluation might already share a proof with other objects. Its isolated cost can then exaggerate the saving. The [screen](../observations/O0123-model-mask.md) addresses the first cost only in part. The security conditions in [I0303](I0303-derived-commitment.md) remain necessary.
