---
id: I0329
from: [I0001, I0109, I0125, I0184, I0266, I0278, I0286, I0317, I0319, I0327, F2313, F2314, O0117, E02549, E02550, E02551, E02552]
keywords: [attention, exact zero, rectangle, marginal distribution, separable bound, optimal transport, monotone coupling, integer basis change, Walsh transform]
---

# When can we omit inner products on a whole rectangle?

The [common moment test](I0278-moment-tail.md) can eliminate many pair witnesses. It still uses one slack per accepted block and all scores. Its [favorable reference](../observations/O0117-triangular-cover.md) on p1024 nearly fits one fewer binary dimension. Instead seek an inequality charged per axis. [Point and group bounds for maximum inner-product search](https://rithram.github.io/research/papers/2012/RG_KDD12.pdf#page=4) motivate considering the geometry of both axes.

## Certificate

Let a positive integer C and public channel functions c give the exact identity C sᵢⱼ=Σₐ cₐ(qᵢₐ,kⱼₐ). The inputs can be transformed or grouped if this identity and membership in the declared alphabets are proved. A channel can be a pair of rotary components. Let the integer exponential vanish at gaps ≥T>0. Use public signed potentials fₐ,gₐ and an integer L. Require

    cₐ(x,y) ≤ fₐ(x)+gₐ(y)                     on all admitted channel values
    Σₐ fₐ(qᵢₐ) ≤ C(mᵢ−T) − L                 on the selected rows
    Σₐ gₐ(kⱼₐ) ≤ L                           on the selected keys.

Then every score on this rectangle is at least T below mᵢ. Use only its intersection with the live causal mask. On the complement use an [attainment proof](I0327-direct-gaps.md) with the same reference, lifting the field reference through an explicit score. No omitted key can tie or affect a rounded attention output. Every live row needs an explicit attaining key. [F2320–F2322](../Akita/AxisBounds.lean) give the integer implication and a slack lift, the latter subject to a bound including the slack itself. The two axis bounds may have different width requirements. An incorrect choice that omits all possible maximizers must fail the explicit proof.

## A necessary test independent of the implementation

Take equally long lists of eligible rows and keys, with repetitions allowed on either side. Permute the key list independently in each channel. The same bound must hold on the sum of these hypothetical scores because every potential is spent exactly once. For a positive multiple of the scalar product, matching the sorted values in each channel maximizes the fictitious total for these two lists. This follows from [F2323–F2324](../Akita/AxisBounds.lean) using the rearrangement inequality. The result constrains even nonlinear potentials selected after seeing all values. It need not constrain a joint channel, a different basis or a decomposition into more rectangles.

This relates the question to [finite transport duality](https://www.math.ucdavis.edu/~saito/data/acha.read.f19/peyre-cuturi_computational-optxport.pdf#page=29) and [monotone matching](https://www.math.ucdavis.edu/~saito/data/acha.read.f19/peyre-cuturi_computational-optxport.pdf#page=34). Determine whether absence of a bad coupling characterizes the existence of a certificate over the rationals. Distinguish that question from finding one with small denominators, few distinct public parameters or acceptable privacy.

## Coordinate choice changes the answer

Take rows ±(1,1), keys ±(1,−1) and mᵢ=T. Every true score is zero. Reversing the second key channel independently makes both fictional scores two, so scalar potentials cannot work. Change each vector to its sum and difference. The inner product doubles exactly. On these alphabets the first key and second query coordinates vanish, so all potentials can be zero. [F2325–F2326](../Akita/AxisBounds.lean) give the obstruction and rotation. Unlike the [Walsh robustness use](I0317-walsh-distance.md), there is no noise model. Public linear combinations of authenticated endpoints cost no new input commitments. New membership and axis constraints still need to be proved.

## Limits to charge

For a fixed family of public masks and parameters, count scalar inequalities on each axis, function columns, new dictionary sizes, parameter storage, disclosure, verifier reads, range digits and padded complement sizes. A polynomial upper bound and a tabulated conjugate can have very different lookup costs. Parameters derived from private inputs must be fixed before projecting claims. A sparse or low-rank causal complement can avoid a full pass. An arbitrary mask may destroy that saving. The existence argument alone guarantees no speedup, and no property of one Q10 execution is assumed for another model.
