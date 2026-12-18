---
id: I0718
from: [I0001, I0317, I0318, I0504, I0516, I0658, I0714, I0716, F2253, F2254, F2255, F3471, F3473, F5153, F5378, F5386, F5388, O0358, O0372, E05132, E05133, E05134, E05135, E05136]
keywords: [Walsh characters, adaptive sign, energy balancing, short projections, deterministic completeness, mask selection]
---

# Can a logarithmic sign choice replace the absolute-mass constraint?

The [direct guarantee](I0714-loose-directions.md) for every choice of support bits uses the sum of absolute values of all honest directions. A small family of signs selected after seeing the masks might exploit the much smaller squared mass while retaining perfect completeness.

Reuse [F2255](../Akita/WalshDistance.lean) to control the joint energy of all slots. Compare averaging over all signs and a constructive sequence of common binary folds. Keep the parity correction fixed independently of the later choice. For a malformed position account for every allowed sign choice in the support count, including selection after seeing the row weights. Determine which cost terms must increase and whether the resulting read remains practical.

## Result

For any supports define xᵤᵢ = (2bitᵤᵢ−1) hᵢ. Assign every site i a public index aᵢ on an ℓ-bit cube with multiplicity at most μ. Add contributions within each index. The squared mass of the whole array after grouping is at most μb times the original squared mass of h, by Cauchy and the unchanged magnitudes in every slot.

[The common choice](../Akita/WalshChoose.lean) uses F2255 as a conditional expectation identity after every prefix. Try adding the aligned entries of the two halves and keep the sum if the total squared mass does not increase. Otherwise keep the difference. The same sign is used by all slots and all pairs at a level. The input size halves at each step, giving linear work in b·2^ℓ after grouping. After ℓ steps the remaining b integers are the signed totals for a single Walsh character χ. [The grouped proof](../Akita/WalshBuckets.lean) includes arbitrary multiplicities and unused indices.

In the [normalized instance](../Akita/WalshTrial.lean), μb·n·67371520 ≤ (2L)² suffices for every response to have a literal two-word representation with honest radius L. The offset p/2 uses p = Σ hᵢ² mod 2, independent of the choice and fixed before the draw. The honest index and replies do not need the early row weights.

With [the tag family](I0717-local-extraction.md), let K be the unconditional radius of the answer map and require 2^d K ≤ 134217726. For each fixed index the one-coordinate extraction is unchanged. [The adaptive count](../Akita/ChoiceTrial.lean) includes even index choices that use both the row weights and the supports. The verifier never has to reproduce the honest selection algorithm. The resulting fixed-data error bound is

```text
max(3/Q, 2^ℓ ((2^d−1)/2^d)^b + 1/Q).
```

This is a local conditional count with authenticated arithmetic and independent draws. [O0374](../observations/O0374-support-costs.md) compares the choices and tests a high-mass example. The large possible row counts say little about how to execute the many site-slot products. Repeated groups, sparse or factored evaluation and deterministic packing are competing directions.
