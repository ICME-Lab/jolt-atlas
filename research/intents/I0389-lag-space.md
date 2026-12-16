---
id: I0389
from: [I0310, I0312, I0364, I0383, F2203, F2516, F2618, E02752, E02753]
keywords: [lag, polynomial convolution, rank, common mask, gcd, multiplicative subspace, channel blocks]
---

# What controls the number of independent lags?

An ordinary [common-column reading](I0310-common-columns.md) and the [twisted reading](I0383-twisted-channels.md) can have the same number of response coefficients. Compare what they must bind in addition. Work in one coefficient lane over a field F after undoing the known permutations. The mask is scalar and fixed. Allow arbitrary weights in F. Write d=D+1 and let j index positions within each block.

    fⱼ(T) = Σᵢ Xᵢⱼ T^(D−i)
    wⱼ(T) = Σₖ Wₖⱼ T^k
    P(T) = Σⱼ wⱼ(T) fⱼ(T)

[The coefficient identity](../Akita/LagSpace.lean) F2646 gives exactly the untwisted lags. Suppose some fⱼ is nonzero. With t the largest degree and h a generator of the ideal of the fⱼ, F2647–F2650 give

    {P} = h · {polynomials of degree < d+t−deg h}.

Indeed take any representation of such a P and reduce each wⱼ modulo a mask of degree t. Collect all quotient terms on that mask. Its extra coefficient has degree below d since P and the sum of remainder products both have degree below d+t. Multiplication by h is injective. This also handles a nonzero constant mask. If all masks vanish then P is identically zero.

## Consequences for choosing a reading

Let r be the rank of the d by j mask. Dividing all fⱼ by h preserves their span dimension. It follows that r ≤ t−deg h+1. Thus

    d+r−1 ≤ dim {P} = d+t−deg h ≤ 2d−1.

- A single common vector gives r=1 and h proportional to every nonzero fⱼ. Both approaches take d readings per lane. An MLE point split on whole Boolean axes has this form. The independent selectors avoid paying for a second short multiplier.
- For r≥2 the [unchanged selector](I0312-shared-fibers.md) can use d·r values. The twisted construction always needs fewer formal values than that. The count ranges from d+r−1 for masks 1,T,…,T^(r−1) to 2d−1 already for the pair 1,T^(d−1). Rank alone misses the second case.
- The middle coefficient is a nonzero linear functional on this space. If fixed and known before the reading, one coordinate can be omitted. A projection of the middle coefficient permits only the corresponding projected saving. Arbitrary linear combinations of lags are not interchangeable with the tested field equation without accounting for reconstruction.
- Over a finite field the dimension fixes the cardinality of possible full polynomials. This limits an encoding supporting exact recovery of all formal lags with no other weight-dependent side information. Restricted weights, authenticated auxiliaries and a single late evaluation require their own bounds. See the [different polynomial model](I0364-band-rank.md).

Computing the lags directly costs d² scalar products of length h₀/d per lane for input width h₀. One can also interpolate at 2d−1 distinct field points using 2d−1 such products plus transforms. In either case price the mask binding, access to the weights, response norm, challenge loss and terminal read before deciding that fewer coefficients will reduce work.

See [F2646–F2650](../Akita/LagSpace.lean) and [axiom inspection](../../bench/akita-opening-chain/results/lag-space/axioms.log).
