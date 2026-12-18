---
id: I0676
from: [I0001, I0407, I0408, I0409, I0411, I0432, I0658, I0673, I0675, F2380, F2719, F2723, F2726, F2729, F2730, F2738, F4619, O0358, E02817, E02823, E04766, E04767, E04768]
keywords: [weak submajorization, simultaneous optimization, greedy allocation, signed digit, worst projection error, sum of largest errors, hinge loss, nonexpansive step]
---

# Can the same Akita coefficient budget minimize all upper tails of the error?

The [original row quantizer](I0409-mass-prices.md) minimizes a diagonal quadratic objective with a common bound on the sum of absolute signed digits. The [sharp mass bound](I0673-capped-mass.md) suggests a different objective for a projection with uncertain inputs. If many error magnitudes can occur, any particular number of the largest ones may matter. Instead of fitting a new quantizer for each such number, ask whether the same code minimizes all these sums simultaneously.

In the [original proof graph](../observations/O0358-theorem-transfer.md) neither F2719 nor F2729 had a direct user in another file. The former bounds the change in the distance to a signed atom set. The latter converts comparisons of marginal gains to a global bound. Combine the two. Suppose an extra unit at residual r leaves T(r) in [0,r] and T is 1-Lipschitz. Then r−T(r) is nondecreasing in r. At any common threshold t one step saves

    (r−t)⁺ − (T(r)−t)⁺ = min((r−t)⁺, r−T(r)).

Thus the same choice of coordinate might be optimal for every threshold. More generally it suffices that the residual paths from different coordinates preserve the ordering of marginal gains. Check the precise cross-coordinate condition and the need for scalar attainability in the actual signed alphabet.

Compare [greedy allocation for separable objectives](https://pubsonline.informs.org/doi/10.1287/opre.34.6.909) and [Schoot Uiterkamp, Lemma 4](https://arxiv.org/pdf/2201.06596#page=7) for the equivalence of weak submajorization, an inequality for every hinge loss and comparison of sums of increasing convex functions. These are existing concepts. The issue here is whether the feasible error vectors of a particular signed quantizer have a simultaneous minimum, what that buys in an inference proof and which inputs break the conclusion.

## One allocation for every threshold

[F4636–F4641](../Akita/UniversalGreedy.lean) use only a family of nonincreasing residual paths rᵢ(n), indexed by the number of units n spent. Assume

    rᵢ(n) ≤ rⱼ(m)  implies  rᵢ(n)−rᵢ(n+1) ≤ rⱼ(m)−rⱼ(m+1).

A common nonexpansive update as above gives this property. Start with no units. Repeatedly allocate a unit to any largest current residual. At every prefix, each current residual is at most each last selected residual. A zero-benefit step is harmless. F4640 reuses F2729 with a common price given by the gain at a largest unused residual. The conclusion applies to any decreasing costs whose gains respect that same order, including every threshold excess.

More explicitly for every budget C on a finite nonempty family one allocation n uses C units and satisfies

    Σᵢ (rᵢ(nᵢ)−t)⁺ ≤ Σᵢ (rᵢ(mᵢ)−t)⁺    for all t and all m with Σmᵢ≤C.

This assertion compares counts. To transfer it to every realizable weight vector, require both that a code at cost at most n achieves the indicated residual and that no other such code beats it in one coordinate.
