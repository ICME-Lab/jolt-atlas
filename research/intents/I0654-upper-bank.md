---
id: I0654
from: [I0617, I0635, I0636, I0647, I0650, I0652, F4440, F4442, F4443, F4444, F4445, F4446, F4447, E04663, E04664]
keywords: [Q40, direction, private upper digit, dense row, marked alphabet, virtual combination, complement, no separate lift]
---

# Can the few remaining high rows use exactly the same three range queries?

In [the wide low construction](I0647-wide-low.md) put B=65536 and W=2²⁰. For a wide band m=2ᵏ with 21≤k≤24, replace a=16 by a=m/W. Now the combined upper value V has exactly the W-element alphabet regardless of k. Choose arbitrary early slots u,e and test the following three expressions for membership in [0,W).

    V = u+B e
    l = R−acV
    l+W−B−(a−1)c

Here R is the biased residual, only indirectly constrained in the field. All three queries can have the same mark as the wide vocabulary. Only use u and e through V. Establish a bounded local integer reconstruction without assuming u or e separately admits a range lift. Give the honest representation with two short physical words. The register, moments and two crossing tests still need their normal checks.

Maximizing the shift was cheap for disclosed high bits. A bank of signed slots costs a full word regardless of whether the actual high part occupies one bit or four. Choose the new split to avoid an extra range test. Assign each high row a consecutive segment of 2560 slots using the already bound band vector in stage and time order. Require a deterministic assignment, cap the total and retain public corrections for over-capacity cases. Determine the marked count bound under the actual 4B dimensions. Compare different table sizes, occupancy and fallback rates. A common exponent for low and high here is a design choice.
