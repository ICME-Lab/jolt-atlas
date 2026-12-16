---
id: O0194
from: [I0423, I0442, I0467, I0480, F3278, F3279, F3280, F3281, F3282, F3283, F3284, F3285, E03414, E03416, E03417, E03418]
keywords: [paired residue, difference lattice, uniform distribution, multiplicity, coverage, exponent window, mantissa]
---

# Exact coupled division needs very few exceptions on independent uniform remainders

With [I0480](../intents/I0480-guarded-pair.md) at B=65536, b=256, C=bB−1 the ordinary five-word box has B⁵ cells, the same number as the full pair of 40-bit remainders. F3284 gives the possible nonzero differences between two codes of one pair. Up to sign these are

    U = (1−B, b−B, b−1, 1, 0)
    V = (B−b, 1−b, 1−B, 0, 1)
    T = U+V.

All three give zero under both linear forms. In each fiber the two high coordinates are ordered componentwise and differ by at most one each. Distinct points have different high coordinates. Thus a fiber has at most three points, and a triple must be a translate of {0,U,T} or {0,V,T}. Let A(S) be the product over coordinates of B minus the span of that coordinate in S. This counts translations into the digit box. The number of unordered colliding pairs is A({0,U})+A({0,V})+A({0,T}). Subtract A({0,U,T})+A({0,V,T}) to count extra preimages, hence holes.

[Integer evaluation](../../bench/akita-opening-chain/results/guarded-pair/collisions.csv) gives 215,327,266,211,823,870 uncovered targets out of 2⁸⁰, a fraction of 1.7811454×10⁻⁷. Full independent enumeration of codes and targets at b=2 and 3 agrees with the corresponding formulas for each fiber size. Only b=256 has the Lean kernel check. The intersection count above is a separate argument.

The [variable test](../../bench/akita-opening-chain/results/guarded-pair/mantissa.csv) uses the same 65,536 simulated uniform pairs at each of 257 mantissas s from 256 to 512, with D=2³¹s. The affine rule needs 183 edge pairs in 16,842,752. The tighter stride using the parity of s needs zero in this sample. Both reconstruct every pair and every endpoint control. The [encoder and experiment](../../bench/akita-opening-chain/research/guarded-pair/README.md) do not model the correlated low bits of a recurrent inference trace or the costs of binding a public directory.
