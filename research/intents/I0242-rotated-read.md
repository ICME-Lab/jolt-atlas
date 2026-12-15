---
id: I0242
from: [I0001, I0035, I0078, I0109, I0160, I0235, I0236, I0239, F0329, F1596]
keywords: [rotary embedding, inverse transpose, rounding remainder, QKV, integer lifting, trace commitment, Maverick]
---

# Can the output projection omit the products before rotary mixing?

For a product rounded by a power of two, if the wide quotient y and checked remainder u in [0,2ᵏ) are already used elsewhere, the unshifted value is 2ᵏy + u − 2ᵏ⁻¹. In the [integer model](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#6-attention) this recovers the rotated pair Z for queries and keys. The [single model point](I0235-integer-products.md) needs the products before rotation. Those raw products can be much larger than the later clamped query or key, and the public transform mixes position with frequency.

At time t and pair i let R(x,y) = (Cx−Sy,Sx+Cy) with the actual rounded table entries. A layer without RoPE uses C = 2ᶜˢ, S = 0. Suppose the determinant H = C²+S² is nonzero in the field. Transport any model output weights (a,b) to

    ((Ca−Sb)/H, (Sa+Cb)/H).

Their inner product with Z is the desired inner product with the old pair. Each transported coefficient depends only on public weights and the time and row location. Interpolate the product of those public coefficients on the Boolean grid as a table. At a non-Boolean point one must evaluate that extension, not divide separately interpolated C and S. Entries repeat over heads. Price the terminal check on a 1,024 by 64 table rather than repeating all heads. The model side retains exactly the old separable projection.

A false integer rotation must not disappear under reduction. Bound the wide quotient, remainder, input row and signed weights first, then bound each component of Z−R(A). Establish injectivity for the actual policy and include all signs and ties. Compare retaining the extra raw pair with a trace already required to prove the two wide values and their shift remainders. Account for the cost of those checks and the public coefficient calculation separately.
