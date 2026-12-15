---
id: I0303
from: [I0001, I0009, I0053, I0097, I0103, I0111, I0119, I0121, I0171, I0257, I0266, I0296, I0297, I0300, I0302, F2083, F2105, F2114, F2116, F2118, O0120, E00545, E00552, E02439, E02440, E02441, E02442]
keywords: [derived commitment, known polynomial, evaluation binding, signed coefficient, matrix factorization, digit expansion, Akita, public input]
---

# When can a public input determine the ordinary commitment to a product?

The [bounded kernel approach](I0302-integer-image.md) uses a new application assumption and needs the integers describing the false equation. Reconsider [the earlier preprocessing argument](../../bench/akita-opening-chain/weight-sampling.md#8-公開前処理と-akita-開示の接続条件) when the weights are registered and the input is public. The final input to the [measured head](I0257-last-decision.md) is determined by an authenticated public final row and the specified normalization. Other stages need their own argument for this condition.

## Two levels of linearity

For a single actual inner digit, write an ordinary commitment as F(Az). A is the aligned linear inner map. F comprises the canonical decomposition, all outer and intermediate transformations and the final encoding. For public u and known z=Vu, register the images of the columns of V. The verifier can recover

    Tⱼ=A V[:,j],     t=Σⱼ uⱼ Tⱼ,     C=F(t).

The result is exactly the ordinary commitment to z. The verifier may read T or check a claimed t by proving the linear equations against a separate Akita registration of T. In the second case fix all t before projecting their equations. Prove the new reduction, including evaluation of the weights u at its terminal and pinning T to the actual model and layout. Applying the same map F to the reconstructed t is essential. Adding the F(Tⱼ) would use a homomorphism which the outer map does not have.

For [the short selector construction](I0296-orbit-projection.md), replace integer scaling by aligned ring multiplication. Register one inner image per mixed group and block. Use the [same physical subring action](I0297-adaptive-orbits.md) on T and on the columns. A public selector and a known model also determine z. Charge the probability that the intended z fails admission, even if a cheating prover never tries to produce that particular z.

## A factorization for wide products

Consider an integer W and known digits uⱼᵦ of xⱼ=Σᵦ qᵦ uⱼᵦ. Choose output scales cₕ and integer coefficients vᵢₕⱼᵦ so that

    Σₕ cₕ vᵢₕⱼᵦ = Wᵢⱼ qᵦ.
    zᵢₕ = Σⱼᵦ vᵢₕⱼᵦ uⱼᵦ,         (W x)ᵢ = Σₕ cₕ zᵢₕ.

Certify each zᵢₕ fits the declared signed width and is one physical digit at the chosen schedule. Ordinary decomposition of a wide dot product introduces nonlinear carries. Instead form the bounded partial products directly. With a common radix, put all digit products of equal exponent in one location until its certified limit is reached. The register can use a different splitting per output row with identical scales and a fixed common layout. The decoder needs the scales. The register must validate the actual coefficients.

For a symmetric independent box |uⱼᵦ|≤c, the largest magnitude of one output is exactly cΣⱼᵦ |vᵢₕⱼᵦ|. Let the symmetric output cap be M and put N=floor(M/c) with c>0. A single scale with coefficient list v can be split between k copies of that same scale, each with total absolute weight at most N, precisely when Σ|v|≤kN. The forward direction is the triangle inequality. For the reverse direction, allocate each signed unit to a distinct slot of a k by N grid. One coefficient can contribute to several copies. The largest required count over rows suffices. This exact criterion holds for the chosen list and box. It does not optimize carries between different scales. For dependent digits from a small scalar alphabet one can use exact minimum and maximum at each feature and add these extrema over independent features.

Every nonzero intersection of an input digit column with a physical block needs an image in that block. Several decoded output scales can share that image within a block. A feature split that puts disjoint input sets in different blocks can reduce the number of intersections. Charge the larger table z, the product decomposition during inference, arithmetic decoding, prover access to T, all Akita groups, transmission and verifier work separately. Compare the [actual basis limit](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-config/src/proof_optimized.rs#L30) with the selected inner geometry. A supported width alone does not ensure one digit.

## What a conflicting answer gives

With correct t, all entries of z known and admissible, the reduction can try to open z honestly at the same point at which the adversary succeeded. If the evaluators disagree and the second proof succeeds, the reduction obtains two unequal accepted evaluations for the same committed statement. Account for the algorithm and probability of honest search exhaustion at the actual reached points. Include binding of any separate T registration. This argument concerns z. Auxiliary digit witnesses, a range proof, transcript composition and model identity retain their own obligations.

Use one isolated statement or an appropriate binding result for the actual batch. A proof of an isolated evaluation need not extend to an adversarially chosen companion commitment. The [abstract example F2134](../Akita/DerivedCommitment.lean) illustrates the logical issue and says nothing about an attack on Akita. A batch of several wholly known tables permits recomputing all its honest evaluations together.

[Theorems F2126–F2134](../Akita/DerivedCommitment.lean) and the [axiom report](../../bench/akita-opening-chain/results/derived-commitment/axioms.log) give the factorization, sharp capacity under the box, map identities and conditional paired acceptance. Neither a particular catalog nor a security level is assumed.
