---
id: I0673
from: [I0001, I0110, I0129, I0435, I0439, I0658, I0666, I0668, F0354, F0521, F0522, F2959, F2963, F2995, F4559, F4560, F4561, F4571, O0358, E04753, E04754, E04757, E04759]
keywords: [accumulator-aware quantization, AXE, capped simplex, weighted order statistic, exact partial sums, signed overflow, attention mass, hardware accumulation]
---

# What is the exact accumulator range after accounting for a normalized input?

[Colbert et al.](https://arxiv.org/pdf/2409.17092#page=6) include the permitted accumulator width in the quantization problem. Section 4.1 considers activations bounded independently. [Section 4.3](https://arxiv.org/pdf/2409.17092#page=9) treats intermediate tiles. In the [early trace study](I0129-trace.md) one operand's absolute sum and the other operand's digit peak bound a partial sum. Our [mass arithmetic](I0435-common-mass.md) can provide extra information, as can cap tests or lookup ranges on particular positions.

Consider the full set of nonnegative integer inputs 0≤xᵢ≤uᵢ with Σxᵢ=M. Fix a signed integer column w. Obtain the maximum of Σxᵢwᵢ and the extrema over all possible partial sums. Count endpoints asymmetrically for a two's-complement accumulator. Distinguish a specified sequence of partial sums from the stricter requirement of safety in every order. If only one tile is allowed to contribute, zero out the other weights while retaining their capacities.

Compare [the sum of the k largest entries](https://web.stanford.edu/~boyd/papers/pdf/cvar_qp.pdf#page=9). For integer caps one could repeat the i-th weight uᵢ times. Instead prove a test using a single integer threshold per extremum, without expanding the caps. Ask next how a free origin or a rounding interval changes that test.

The cap on each input, the mass identity and the column must be justified independently. A kernel may require the bound on a different representation, including a shifted or reduced input digit. Proving an integer envelope for one layout does not establish that the hardware uses it or that a field equality lifts.

## Result

[F4616–F4621](../Akita/CappedMass.lean) assume nonnegative integer caps and 0<M≤Σuᵢ. For an upper bound H on the final sum it is necessary and sufficient to exhibit one integer t with

    M t + Σ uᵢ max(wᵢ−t, 0) ≤ H.

Indeed fill the available positions in decreasing order of weight. A maximizing row exists by induction on M. Its least occupied weight is such a threshold whenever the bound holds. At every level above that threshold all capacity is used. At every level below it all positions are empty. Ties contribute no excess. One can compute a threshold once from the column without enumerating row values or materializing individual units of mass.

For every possible partial sum to lie in [−L,H], apply the same test to max(w,0) with H and max(−w,0) with L. For example, with u=(2,3,3), M=4 and w=(10,4,−6), independent upper bounds give 32, the mass times the peak gives 40 and t=4 certifies the sharp 28. The input (2,2,0) attains it. The smallest partial sum is −18, while the smallest full sum is −14. The latter must include one unit with weight at least 4.

The necessity applies to the full capped simplex. On a proper subset these certificates remain sufficient. A signed input or a different tile layout may require different tests. A known zero mass under these caps forces the zero row.
