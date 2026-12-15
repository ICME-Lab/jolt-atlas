---
id: I0299
from: [I0001, I0010, I0018, I0037, I0051, I0062, I0064, I0114, I0231, I0265, I0266, I0296, I0297, F0007, F0010, F0047, F2071, F2075, F2081, F2085, E02421, E02424, E02425]
keywords: [integer ball, selector entropy, Euclidean norm, theta series, conditional signs, sparse projection, challenge alphabet, Akita]
---

# How much energy does a short projection need?

In [I0296](I0296-orbit-projection.md), 31 signed terms on 128 coordinates give more than 129 bits of choices. Reducing the length of the orbit shrinks either the projected rows or the bound partials. The cost can be a larger magnitude, a greater number of shifts or a smaller mixed block. Study the best possible size under a cap and a squared norm bound, keeping the projection separate from the PCS sampler. Compare [the challenge space conditions on page 8](https://opencryptology.org/2025/1903/versions/20260428T172000Z.pdf#page=8) and [the earlier selector layout](I0064-smaller-ring.md).

## An exact integer count

For S=2^(d+2), integer coefficient cap a and squared norm budget k, let B(S,a,k) be the number of vectors on S coordinates with each |vⱼ|≤a and Σvⱼ²≤k. Use the truncated [theta series](https://mathworld.wolfram.com/ThetaSeries.html). Equivalently start at B(0,a,k)=1 and sum B(S−1,a,k−t²) over −a≤t≤a with t²≤k. A codebook of L distinct vectors exists exactly for L≤B. The radius is squared throughout. To count the unrestricted ball take a≥floor(√k). Intersection with additional implementation restrictions can reduce capacity.

For p=5 mod 8 with the hypotheses of [F2071](../Akita/OrbitProjection.lean), assume 8a²<p. Every pair of distinct vectors differs by a unit after reduction. Zero is eligible because the test needs the difference between choices. Testing a fixed false ring residual with independent uniform indices at each row has loss at most 1/L. Repeating t times with independent indices on the same fixed discrepancy has loss at most 1/Lᵗ. This only applies when every ring equation has to hold. A subsequent randomized scalar reduction needs its own accounting.

## Make the two counts compatible

A lexicographic prefix of the ball can favor positive or negative values, which can spoil the signed concentration bound. Choose L distinct entries, then multiply by independent signs per coordinate and row. This does not require sign closure.

- Fix the signs. The sign changes are injective at each row even when different rows use different signs. Apply the collision count to the independent indices.
- Fix the indices. The absolute values are now known. Each intended coefficient is a signed sum. Establish its squared mass bound before applying the [sign count](I0297-adaptive-orbits.md). In particular, with g mixed blocks and an absolute digit bound b, the mass is at most gkb². A large last digit can also use the bound a² times its entire squared mass. The smaller of the two certificates can be used for each orbit.

For Lᵗ≥2^λ and the hypotheses of F2085, the fraction of pairs of tapes giving either a missed fixed discrepancy or a projected coefficient reaching 32768 in magnitude is at most 2^(−λ)+2^(−136). This is a union of two counts on a product space. It does not condition the collision estimate on shortness. A malicious prover cannot be allowed to keep drawing until favorable. Public randomness, generation work, validation of indices, placement, registration and all subsequent proof obligations remain.

## What the result optimizes

For an integer target λ and a fixed repetition count, the least k meeting B(S,a,k)ᵗ≥2^λ is optimal for this injective per-row encoding at the stated S and a. This does not prove optimal security among all ways of correlating selectors. Coefficient bounds, probability of a missed projection, exact sampler cost, number of nonzeros, norm assumptions in the later PCS and storage of the underlying model are different resources. Reusing an existing PCS distribution can remain cheaper.

[The formal statements F2095–F2103](../Akita/SelectorEnergy.lean) and [axiom checks](../../bench/akita-opening-chain/results/selector-energy/axioms.log) cover the count, index capacity, unit test, independent repetitions and opposite conditional bounds. No sampling procedure or production transcript is assumed verified.
