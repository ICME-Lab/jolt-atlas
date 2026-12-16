---
id: I0452
from: [I0417, I0424, I0446, I0447, I0448, I0449, I0450, F3039, F3040, F3041, F3044, F3045, F3046, F3058, F3065, F3073, E03165, E03177, E03187, E03191, E03194]
keywords: [radius crossing, host witness, integer norm, threshold events, pivot, binary search, half ties, Gated DeltaNet]
---

# Can the host find the canonical crossing without a long sweep?

The [radius certificate](I0449-radius-pivot.md) depends only on selected codes and the final progress index. A host still needs to find them. Searching all 129·(65536²+65536) individual steps would be impractical. A baseline already searches the whole-divisor rows and then scans at most 129 coordinates at the final transition. Compare a shorter search and direct selection of the weighted crossing.

## A bracket independent of the observed distribution

Use the augmented signed integer input x from [I0446](I0446-radius-crossing.md), q=65535 and m=floor √(Σxᵢ²). On the same lattice choose

    d₀ = 1 + q (floor((m−23164)/(q·23164))+1),
    d₁ = 1 + q floor((m−23177)/(q·23177)).

By F3081 these lie in [65536,2⁴⁸]. They bracket the real radius since

    23163 d₀ ≤ m < m+1 ≤ 23164 d₀,
    23177 d₁ ≤ m < m+1 ≤ 23178 d₁.

The stabilizer lower bound is essential here. For the 129 entries, an integer norm bound W implies 100Σ|xᵢ|≤1136W. If 2|yᵢ|≤2|xᵢ|+d then 16Σyᵢ²≤(4W+23d)². Apply this once to the codes multiplied by d₀ and once in reverse at d₁. F3085 proves that the first row passes and the second fails, with ties included.

## Bounded number of jumps

Between d₀ and d₁ each rounded magnitude can only increase. Each difference is at most |xᵢ|(1/d₁−1/d₀)+1. The continuous length changes by at most 15, giving a total of at most floor(15·1136/100+129)=299 unit jumps. This is a bound on the full bracket. A given coordinate can contribute more than once.

For each positive magnitude k strictly above its initial code through the final magnitude, the change occurs when the descending divisor first reaches at most

    floor((2|xᵢ|−[xᵢ<0])/(2k−1)).

Round this threshold down to the divisor lattice. Charge 2k−1 units of energy at that transition. Process events by decreasing new divisor, then increasing coordinate. A jump bringing the total above the budget selects the preceding vector. The same mechanism handles a zero pivot at exact energy. The spike in squared energy at this last transition is one unit in magnitude by F3046. Multiple events at the same coordinate of the same step, if any elsewhere, would be ordered by increasing k.

## Scope

[Formal results](../Akita/RadiusSearch.lean) and [axiom checks](../../bench/akita-opening-chain/results/radius-search/axioms.log) cover the endpoints, event predicate, ordering of the magnitudes and jump budget. The host computes a squared length in an unsigned 128-bit accumulator, which is safe under the input bound. Its integer square root, scratch arrays and sorting do not enter the proof. The reduced relation still checks the vector. Code correctness and the fastest schedule are separate empirical questions.

The [constructed panels](../observations/O0174-radius-search.md) favor the narrower binary search for dense rows. Sorting helps most on sparse or ordered increments. Keep this question open for a real read distribution. The differences do not change the proof relation.
