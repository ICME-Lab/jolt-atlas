---
id: I0152
from: [I0001, I0102, I0104, I0128, I0145, I0147, I0150, I0151, F0202, F0410, F0511, F0512, F0661, O0014]
keywords: [sumcheck, GKR, grand product, LogUp-GKR, equality polynomial, split-eq, bilinear interpolation, finite differences, leading coefficient, small values]
---

# Which product-tree dot products are already known to the prover?

[O0014](../observations/O0014-attention-cost.md) identifies two expensive parts of the complete attention check. Both reduce an ordered binary tree one layer at a time. The scalar tree multiplies factors z−u. The fraction tree [merges](../Akita/Poles.lean) two numerator and denominator pairs by (n,d) ⋆ (v,w) = (nw+dv,dw). The prover then applies the same sumcheck with the second coordinate weighted by a fresh ρ.

## Existing work to retain

[Gruen](https://eprint.iacr.org/2024/108) factors out equality, [Dao and Thaler](https://eprint.iacr.org/2024/1210) split its table, and [Bagad et al.](https://opencryptology.org/2025/1117) exploit small values and interpolation. The [prior-work review](I0104-prior-work.md), [shared bins](I0128-shared-bins.md) and the [earlier decision log](../../decision-log/LOG.md#L273) already use these ideas in other parts of the prover. Keep the current order of challenges, the same proof format and all verification equations. The question here is what can also be reused across consecutive GKR layers, including [the weighted lookup](I0150-shared-attention.md).

## Look across the layer boundary

Let M be a bilinear operation, scalar multiplication or the new scalar projection of ⋆. For consecutive child pairs (a,b) and (c,d), write ℓ(u,v,t)=u+t(v−u). Sum over all suffixes with the same equality weights w. Then

    Σ w M(ℓ(a,c,t),ℓ(b,d,t)) = A + t(B−A) + t(t−1)C
    A = Σ w M(a,b)
    B = Σ w M(c,d)
    C = Σ w M(c−a,d−b).

[F0202](../Akita/WordFold.lean) and [F0410](../Akita/LowProjection.lean) already give the scalar interpolation. Apply the second lemma three times to get the fraction identity with its fresh linear projection.

The preceding layer supplies its final two values at one suffix point, then the prover prepends the new interpolation challenge. Consequently the two values just sent are exactly A and B at the start of the next layer, before multiplying by the new equality factor. For fractions project both earlier pairs using the new ρ. The old mixed scalars alone would not suffice. Only C needs a scan. For the lowest scalar layer the two differences cancel the same z and their product is bounded by 65535². This term needs no extension multiplication of its inputs.

In a later round let p be the equality prefix and x the current equality coordinate. The old claim is S=p((1−x)A+xB). From A and C alone the prover can recover the linear term p(B−A)=(S−pA)/x for x≠0. When x=0 the claim supplies pA and we compute B directly. This never divides by the prefix. Reconstruct the exact messages at t=0,2,3 with the outer factor (1−x)+(2x−1)t. Inconsistent instances must still fail the original terminal check.

## Test

Check the bilinear identities, the carried pair against a dense fold, zero coordinates, zero prefixes, signed integer bounds and the two equality splits. Compare full packets and the older single-head example byte for byte. Time both trees on the same requests. Track each new buffer and any additional reads, including during Fold, separately from arithmetic counts. This optimization targets the prover. It does not address the quantity of public data.

## Arithmetic and storage

[The endpoint lemmas](../Akita/TreeEndpoints.lean) give both projected identities, the two choices of endpoint, the signed word bound and the exact count. At a layer with d≥1 sumcheck rounds, the first scan has 2^(d−1) groups of four values. The original sums use three gate evaluations per group over 2^d−1 groups. The new sums use one for the first scan and two for all the rest. This removes 3·2^(d−1)−1 evaluations. Over N=2^b leaves the savings are 3N/2−b−2. This counts bilinear gate evaluations inside the sums only. It excludes the first tree construction, the equality multiplications, the intermediate folds and evaluation of the reconstructed messages.

The [counts](../../bench/akita-opening-chain/results/endpoints/counts.csv) use 57 scalar trees of 4096T leaves each for the residual proof. Each attention layer has scalar trees of 16384T, 8192T, 1024T and 8T² leaves and a fraction tree of 8T² leaves. Add 2048T scalar leaves in one interval tree at smaller capacities or four equal interval trees at T=1,024. At each scalar bottom layer keep 16-bit keys and store the first products using z²−(u+v)z+uv. Only after the first challenge is the folded half written in the extension field. This changes the largest scalar leaf array from 256 MiB to 32 MiB. Fraction numerators are already extended.

[The same helper](../../bench/akita-opening-chain/research/attention/endpoints.inc) evaluates the unchanged messages for both trees. The range phase includes setup and the weighted bin calculation. The ratio of evaluation counts alone is not a speedup prediction.

The [four paired replays](../observations/O0016-tree-cost.md) reproduced all files byte for byte. Shorter tree phases did not always imply a lower overall peak.
