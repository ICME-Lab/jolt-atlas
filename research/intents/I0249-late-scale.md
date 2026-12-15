---
id: I0249
from: [I0001, I0175, I0187, I0208, I0216, I0218, I0244, I0245, I0246, I0247, I0248, F1422, F1619, F1622, F1623, O0092, O0093]
keywords: [LogUp, grand product, weighted sumcheck, virtual low digit, change of variables, rescaling, public coefficient, late binding]
---

# Can normalized endpoints use the original product tree until the last few rounds?

The [low denominator](I0245-normalized-leaf.md) is t⁻¹(z−L). The occurrence side can use a [grand product](I0175-multiple-roots.md) with count bits, as in [FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md), or a fractional reduction. Both have bilinear gates. Consider the last gate layer. Each position i joins two children with lifts t₀(i), t₁(i) constant on large aligned subcubes. For a product, the children are the original z−L. For a fraction use the original pair (1,z−L). Preserve the entire original upper tree and the last-level prefix that folds only coordinates on which the two scales are constant.

At the remaining small cube, suppose the current claim has weight E(i). Change both children at i to A(i)/t₀(i) and B(i)/t₁(i). Change the public weight to the multilinear interpolation of the Boolean values E(i)t₀(i)t₁(i). The sum is unchanged. The next rounds can use an ordinary cubic sumcheck. At the new point evaluate the whole public table, including any zero padding convention. A product of its individual interpolants is generally wrong. For an old equality weight, keep that weight outside and interpolate the product of the two lifts as a single table if that reduces message cost. Check which polynomial the verifier actually evaluates before making a cost claim.

Analyze the case of two independent comparison shifts using [I0216](I0216-two-points.md). Apply the known correction for the copy coordinate before changing the scales. At the final child interpolation, recover the normalized denominator at a point of the original leaf cube, keeping the public numerator if present. A constant padding child should use a public scale of one. Check every detail of the terminal used by [I0247](I0247-row-sum.md), including a router covering only 128 rows.

Test leaf-major and role-major orders using actual Maverick shifts. Charge the size of the remaining cube, extra rounds or samples, length and type of the final read, any work needed before the pole is sampled and soundness at the change of variables. A proof of the gate identity alone does not establish the multiplicities or the source trace.
