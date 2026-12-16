---
id: I0383
from: [I0001, I0010, I0021, I0230, I0266, I0296, I0300, I0303, I0312, I0380, I0381, I0382, F0005, F2071, F2105, F2192, F2604, F2615, O0082, O0120, E02735, E02736, E02737]
keywords: [Akita Fold, Frobenius, cyclotomic automorphism, inner dimension, cross-correlation, short challenge, registered weights, lag]
---

# Can signed permutations compress the remaining long channel axis?

In [the two-panel relation](I0381-panel-tensor.md) the weight response still has sh coefficients. With the [routed model layout](I0230-single-root.md), the width h for gate and up can include 128 separate expert domains. Try a different challenge order once a token reading has fixed a channel mask. The following statement is for one bound inner product, including a weight row contraction that may have been sampled earlier.

## Twisting the weights

Let R be a commutative ring with unital endomorphisms σʲ composing by addition of nonnegative indices. The intended instance has R=𝔽ₚ[U]/(Uˢ+1) and σ equal to p-th powering. For odd p and power-of-two s, U ↦ Uᵖ is a [signed permutation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-algebra/src/ring/cyclotomic.rs#L123) of the coefficient positions. The same is true of every iterate. In particular σᵏ(c) has the same digit histogram up to signs and the same absolute bounds as c.

Split h into d=D+1 equal chunks, padding the end with zeros. Let Wₖ and Xᵢ be the weight and query vectors of one chunk. The dot below pairs the remaining positions. Bind all lag values before the challenge. For 0≤l≤2D use

    Pₗ = Σ_{D−i+k=l} σˡ(Wₖ) · σᴰ(Xᵢ),
    P[D] = σᴰ(Σᵢ Wᵢ · Xᵢ).

The middle value is prescribed by the application. For a fresh short c compute one response z of width h/d in ring words and test

    z = Σₖ σᵏ(c Wₖ),
    Σᵢ σᴰ⁻ⁱ(z) · σᴰ(Xᵢ) = Σₗ σˡ(c) Pₗ.

Each pair (i,k) contributes exactly once. With a base-field query the lag is an ordinary cross-correlation followed by a permutation. An extension-valued query with base weights can be split into base components. Treating the extension coordinates as fixed scalars under the base-ring permutation requires this separation.

## What has changed?

[The shared-selector argument](I0312-shared-fibers.md) applies one unchanged symbol to every reading. Here each reading uses its own inverse shift of the common response, up to an overall shift by D. There are 2d−1 lag values where separate pairs would cost d². This changes which aggregate is required. It does not allow recovery of the entire matrix of pairwise inner products.

For Wₖ=Σᵤ aᵤ Wᵤₖ with row weights aᵤ, a common R-linear H gives

    H z = Σᵤₖ σᵏ(c aᵤ) H(σᵏ(Wᵤₖ)).

Use the registered images in this order. Permuting an old image is generally incorrect since the map need not commute with σ. Neither the outer digit decomposition nor the visible Akita commitment is assumed linear.

The lag coefficients may be dishonest. Their error polynomial in c is linearized, and c has only small digits. Its root count over the whole field alone is too weak. The remaining tasks include estimating intersection with the actual alphabet, explaining how the true bounded z is authenticated, and pricing the lag computation and any required query binding. The identity does not show a speedup.

See [F2616–F2619](../Akita/TwistedChannels.lean) and [axiom inspection](../../bench/akita-opening-chain/results/twisted-channels/axioms.log).
