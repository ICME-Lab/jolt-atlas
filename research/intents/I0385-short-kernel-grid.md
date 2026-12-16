---
id: I0385
from: [I0296, I0297, I0383, I0384, F2068, F2069, F2070, F2072, F2073, F2616, F2617, F2620, F2621, F2622, F2623, E02736, E02737, E02740, E02741, E02742]
keywords: [Akita short challenge, Frobenius, digit grid, signed support, split component, conditional error, small alphabet]
---

# How much soundness survives on actual small digits?

Write S=2m and take a ring map π into one degree-m field factor with θᵐ=r, r²=−1 over the prime field. [F2070](../Akita/OrbitProjection.lean) gives the irreducible binomials for the appropriate primes and dimensions. The challenge has S small integer coefficients in B. In the power basis of this factor its ith coordinate is

    cᵢ + r cᵢ₊ₘ.

Assume the sum of squared differences of any digit pair is less than p. Equality of this coordinate then forces equality of both integer digits by F2068. Thus the map on words is injective even in one factor.

Fix all [lag discrepancies](I0383-twisted-channels.md) before drawing c. Choose a factor seeing a nonzero discrepancy. In the field the error equation is linearized, since π commutes with p-th powering. By [the pivot result](I0384-frobenius-pivots.md), for degree index at most s the words hiding this error are determined by at most s pairs. No union over the number of factors, nonzero entries or possible pivot sets is needed. This argument needs an actual nonzero component. It does not apply to an arbitrary ring with a nilpotent part.

## Full alphabet

For independently uniform digits the fractional bound is |B|^(2s−S), capped at one. With d chunks, s=2d−2. At S=256, d=32 the 256 independent signs give 132 bits of loss. A fixed weight shell uses a different count.

## Fixed number of nonzeros

For uniform signed supports of size k let a=4(d−1)≤S. Pad the pivot set to a digit positions. There are at most

    Σⱼ binom(a,j) 2^j,    max(0,k−S+a)≤j≤min(a,k)

distinct restrictions, since every restriction must extend to exactly k occupied positions. Divide by binom(S,k) 2^k. The full shell assumption matters. A sampler using a subset requires its own denominator and may admit a tighter projection count. Nonuniform sampling needs control of actual mass.

The exponent prices only a single lag test with a fixed false vector and a correct response. It does not cover an invalid preimage of the inner map, retries, selection of a query after this draw, recursion or the noninteractive protocol.

See [F2624–F2630](../Akita/ShortKernelGrid.lean) and [axiom inspection](../../bench/akita-opening-chain/results/short-kernel-grid/axioms.log). The Lean result gives the injective restriction for any subset and the full-grid bound. The shell sum above is the combinatorial specialization.
