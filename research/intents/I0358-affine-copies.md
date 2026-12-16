---
id: I0358
from: [I0001, I0152, I0154, I0167, I0194, I0216, I0256, I0266, I0288, I0289, I0342, I0351, I0357, F0734, F1226, F1479, F1992, F1994, F1995, F1996, F2000, F2001, F2011, F2391, F2392, F2445, F2450, O0129, E02642, E02643]
keywords: [affine leaf, shared scalar, independent trials, product tree, GKR, deferred linear form, signed ternary, rank obstruction, Akita]
---

# Which private slopes allow one last product for all trials?

The [two-point method](I0216-two-points.md) contracts the last copy axis when the leaf differences are public. For [binary count products](I0351-dummy-digits.md) the two independent dummy values multiply the same private digit. The direct secant correction then involves a private product. Instead contract the full parent after the previous level has selected its copy coordinate. Both root comparisons still use the original fixed sources at their respective independent points.

## A common scalar on one side

On each Boolean parent i suppose the left leaf of trial j is aᵢⱼ+bᵢⱼ xᵢ. The right Rᵢⱼ may be any affine form of fixed sources. Write wᵢⱼ for the already fixed trial weights, including public masks. The contracted gate is

    xᵢ Hᵢ + Dᵢ
    Hᵢ = Σⱼ wᵢⱼ bᵢⱼ Rᵢⱼ
    Dᵢ = Σⱼ wᵢⱼ aᵢⱼ Rᵢⱼ.

At a dummy leaf with public key k use a=z−u and b=u−k. Its sibling at key h has R=z−u+(u−h)y. All four coefficients of the combined gate Axy+Bx+Cy+E are public, even with arbitrary untrusted field digits. A can be zero. This contraction needs neither a division nor a conditioning event. For the previous sibling claims to remain available, keep the copy bits among the suffix coordinates being read, away from the retained sibling bit.

Use the full two sibling values as in [I0288](I0288-asymmetric-leaf.md). The first curvature uses x and H only. At the first new coordinate freeze D at the new coordinate and old suffix, with weights Q. At every later normalized equality round its scalar contribution is unchanged. At the end, let P be the weights of the final point. If there is just one cell and no such round take P=Q=1 and check the gate directly.

Bind just X, intended as Σ Pᵢxᵢ. With a fresh t the running target S becomes

    S+tX = Σᵢ [t Pᵢ xᵢ + Σⱼ wᵢⱼ (X Pᵢ bᵢⱼ+Qᵢ aᵢⱼ) Rᵢⱼ].

A false S with correct X fails identically. A false X fixes at most one t. This leaves one combined affine statement on original sources, with arbitrary public coefficients. A separate transpose or sumcheck may be required to turn it into an available Akita opening. This step adds at most 1/q error after the quadratic rounds. The comparison error, commitment security and transcript conversion remain separate.

## Cost and boundary

Take n=2ᵈ parents before adding a trial bit, d≥1. In the [materialized schedule](I0289-projected-fractions.md), the last rank-one reduction on N parents uses 4(N/2)+6(N/2−1)=5N−6 field multiplications for the message and fold arrays. With two trials this is 10n−6. Contraction costs 5n−6, one multiplication by y per parent for H and one per parent for the pending dot product if the public QᵢCᵢ are already prepared. The latter supplies the product-only running sum for the subsequent rounds. These 7n−6 operations omit the public coefficients, the original leaf construction, upward work on both copies and the new linear statement. Precompute only when the transcript allows it. A reused table key across several digits can amortize some of the public work. The count alone implies no speedup.

There is a specific obstruction when both sides change independent directions. On four independent inputs from {−1,0,1}, a xy+b uv with ab≠0 in odd characteristic cannot equal a single product of two arbitrary affine forms plus an affine term. Set u=v and recover the homogeneous quadratic by second differences on the grid. The first factor has a kernel on which the target quadratic is nonzero. This applies to larger alphabets containing the same grid. It leaves open the two-symbol case and protocols using additional claims.

[F2478–F2482](../Akita/AffineCopies.lean) establish the contraction, dummy specialization, terminal identity, scalar loss and obstruction. See the [axiom inspection](../../bench/akita-opening-chain/results/affine-copies/axioms.log).
