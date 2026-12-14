---
id: I0164
from: [I0001, I0102, I0117, I0118, I0147, I0150, I0152, I0154, I0156, I0162, F0406, F0720, F0722, F0723, F0726, F0727, F0733, F0734, F0756, F0817, F0819, O0018, O0020, O0026]
keywords: [range proof, grand product, GKR, small values, split-eq, round batching, common shift, leading coefficient, finite difference, sumcheck]
---

# How long can the leaves of a range tree stay in 16-bit words?

[O0026](../observations/O0026-energy-window.md) leaves about 9.2 seconds of attention range work and 1.7 seconds of residual trees in a 1,024-position request. The final tree layer starts with 16-bit words, but each factor has already been shifted by a random extension element. The [previous endpoint method](I0152-tree-endpoints.md) delays expansion through one round.

Use the evaluation grid and round batching of [Dao et al. §§5–6](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf#page=8) and [Jolt's split equality weights](https://jolt.a16zcrypto.com/how/optimizations/eq.html). Specialize them to the two known endpoints, a common shift and the [weighted round](I0154-weighted-rounds.md) already used with the Akita reads. The claim, all messages, any interleaving of different leaf consumers, the number of challenges and the point at the opening must stay unchanged.

## Nine signed moments for two rounds

In each group of eight words, four adjacent pairs (aᵢⱼ,bᵢⱼ) have a fast index i then a slow index j. At each of the four corners the product is Pᵢⱼ=(z−aᵢⱼ)(z−bᵢⱼ). Let Q(t,x,y,k)=x+t(y−x)+t(t−1)k. Write Δ₁ for the difference along i and Δ₂ for that along j. Compute

    Kⱼ = (Δ₁ a)ⱼ (Δ₁ b)ⱼ
    Dᵢ = Δ₂(ab)ᵢ − z Δ₂(a+b)ᵢ
    Hᵢ = (Δ₂ a)ᵢ (Δ₂ b)ᵢ
    M  = (Δ₂Δ₁ a) (Δ₂Δ₁ b)

This is two K terms, four unshifted components of D, two H terms and one M. Multiply them by suffix equality weights and sum. A terminal pair from the preceding layer already specifies both endpoints for the fast variable. Its missing leading coefficient is the affine interpolation of the two sums K at the old coordinate for j. After drawing r for the fast variable the next difference and leading coefficient are

    Q(r,D₀,D₁,K₁−K₀),   Q(r,H₀,H₁,M).

These equations require no division by a coordinate or by a prefix weight. When both new coordinates are known, read the words a second time, apply the four equality weights and subtract from z. The resulting table has one quarter as many extension entries as input words. This changes the first stored table in the bottom reduction. The tree still needs its internal product layers, and the earlier full-request high-water mark may not move.

## Scope

Each mixed difference has magnitude at most 131070. Use signed products and reduce only after the weighted sums. Check the signed accumulation bound, the shifted second-round difference, the mixed leading term, both restored columns and equality at 0 and 1. Measure the full roots-to-leaves tree including the restoration. Preserve both the unweighted reference and the weighted verifier. The LogUp fractions carry a different numerator and are out of scope here.

## Result

[F0829 through F0840](../Akita/ProductLeaves.lean) give the identities and bounds. The [eight paired requests](../observations/O0028-product-leaves.md) retain the original verifier and saved examples. These reductions improve host time in the long cases. The change does not address the size of the normalization labels or reduce the full-process peak reliably.
