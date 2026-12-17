---
id: I0548
from: [I0001, I0071, I0268, I0473, I0522, I0523, I0527, I0537, I0544, I0545, I0546, F1749, F3039, F3545, F3547, F3548, F3605, F3668, F3670, F3672, F3673, F3674, O0240, E03841, E03843, E03844, E03845, E03846, E03848, E03849]
keywords: [discrete normalization, exact rounding, direction refinement, Akita, rectangular alphabet, coprime strides, weak product, virtual digit, affine projection]
---

# Can three short sources cover the entire ladder with a five-bit refinement?

The [translated cover](I0545-direction-cover.md) uses four sources if each has at most six bits. At j=5 they have widths 5,5,1,5. Keeping the first two together would need a ten-bit plane. Revisit the [small linear grid](I0071-pair-grid.md). In the ordinary ladder the widths at the very top have a known common stride. There is no need to realize every nearby width.

## A rectangle with two strides

Let B=65536, r=32 and N=Bᵖ. Keep the minimum p≥0 with d≤2048BN. Retain the original [ladder](I0522-radius-ladder.md) including its low extensions in their own units. If p>0 then d>2048N. Use the fixed 65536 triples

    0≤i<32,   0≤k<64,   −16≤J<16.

As usual H=32A+J. Check A separately. The [biased remainder](I0544-direction-key.md) is R=X+⌊d/2⌋−dH. Use p additional full digits representing 0≤z<N. Apart from the tiny case the virtual low is

    l=R−ez−Ci−Tk.

For W=B+(N−1)e, require 0≤e≤B, 0≤C≤W and 0≤T≤W+31C. The full low, then z, i and k, cover precisely the interval of length W+31C+63T. Both signs of input use upward ties.

* At the top d=B+(2048N−1)c with 1≤c≤B use e=c, C=Nc, T=32Nc.
* For 2B≤d≤1024BN take e=B when d≥B(N+1), else ⌊(d−2B)/(N−1)⌋. The latter has N>1, N≥B, d>2048N. Here d−B−N<W≤d−B. In both cases W+B≤d≤1024W.
* For d≤32W take T=(d−W) mod 31 and C=(d−W−63T)/31. For d>32W solve 31q≡32W−d mod 63 with 0≤q<63, take C=W−q and T=(d−32W+31q)/63. The inverse of 31 modulo 63 is −2. In the first case 63≡1 modulo 31. The width margins guarantee both overlaps.
* For B≤d<2B use N=1, l=R−(d−B)(k−32), i=16(k−32). Membership of i forces k−32 in {0,1}. Use the same rectangle and an affine equality restricted to these rows. Multiplying R by a large factor could obstruct the [asymmetric lift](I0523-folded-prefix.md). Every row here uses coefficient one on R.

The top band is the ordinary one with exponent 11+16p. Its immediate predecessor band ends at 1024BN. A finer unit below the ordinary ladder has d≤2B. The same digit counts as [the scalar optimum](I0545-direction-cover.md) apply. The arbitrary-divisor cover remains useful outside these hypotheses.

## The Akita condition

Center i and k by subtracting 16 and 32. For the [measured six-bit parameters](../observations/O0240-weak-pairs.md) a common surviving multiplier of mass at most 62 and a recomposed response cap of 32767 suffice at radix 2²⁰. Require complete aligned coefficient words, including padding. At tiny divisors a whole word of the first coordinates can be virtual. For u=k−32 substitute 16u−16 in the mixed key. A matched centered i′ has |16+i′|≤31. A multiplied discrepancy then costs at most 16·32767+62·32. This calculation requires the affine substitution over the whole word. Keep the original plane and check the extra equality separately in a mixed word.

Price the common multiplier, level of packing, registration, commitment and final opening, the public or authenticated choice of e,C,T and branch, exact multiplicities, the remaining range occurrences and the digit projections. This removes a short plane under explicit hypotheses. It does not by itself remove any scalar histogram occurrence or predict end-to-end performance.

[F3687–F3694](../Akita/RectangularStride.lean) and the [axiom audit](../../bench/akita-opening-chain/results/rectangular-stride/axioms.log) establish the interval and weak discrepancy claims for the 32 by 64 grid. The adjoint projection and physical plan still have to satisfy their hypotheses.
