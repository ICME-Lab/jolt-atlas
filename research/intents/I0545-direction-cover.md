---
id: I0545
from: [I0001, I0268, I0514, I0527, I0531, I0537, I0538, I0544, F1749, F3039, F3548, F3549, F3605, F3606, O0225, O0240, O0246, E03758, E03768, E03821, E03823, E03829, E03830, E03831, E03832]
keywords: [fixed alphabet, input direction, normalized state, variable remainder, capacity, translated intervals, weak key, Gated DeltaNet]
---

# Can one alphabet cover every divisor at the scalar word limit?

The [coarse input](I0544-direction-key.md) has two roles. We need a signed digit J and the low part of a variable-width residual. A public type can distinguish different widths, but the union of the small dictionaries can exceed one ordinary table. Reuse the displacement bit from the [recurrent proof](I0537-feedback-cover.md) on this single residual.

## One dictionary

Fix B=65536, r=2ʲ, 1≤j≤8, m=B/(2r). Use exactly the m·2·r=B triples (u,v,J), with 0≤u<m, v in {0,1} and −r≤2J<r. For a divisor d≥B set p to the least nonnegative integer with d≤2mB^(p+1). Use p additional full digits representing 0≤z<N=Bᵖ. Put M=mN, H=rA+J. Define

    C=min(B,floor((d−B)/(M−1))),    W=B+(M−1)C,    T=d−W.
    l=X+floor(d/2)−dH−C(u+mz)−Tv.

Check 0≤l<B as a virtual low. The M starts spaced by C cover [0,W) with intervals of length B. The second copy displaced by T covers up to d. When C=B, T≤MB=W. Otherwise T<M−1. At p=0 we have M≤B. At p>0 minimality gives d>2M, so if M>B the stride is positive and M−1≤W. This last argument extends the old cover to arbitrarily many upper digits.

Every admitted pair gives exactly H=RN(X/d) and A=RN(H/r). No later operation may use the choice of u,v,z when representations overlap. Authenticate p and both coefficients before sampling. Reconstruct the residual and normalized state as integers. In particular bound A separately. The extended bands of [I0544](I0544-direction-key.md) can use the same test in their own units.

## Scope of optimality

With A fixed at zero, a numerator dJ+t−floor(d/2) attains any of the r refinements and any of the d shifted remainders. Any deterministic reconstruction from q values of B possibilities alone needs B^q≥dr. At p=0, dr>B. At p>0, dr>B^(p+1) by minimality. In both cases dr≤B^(p+2). The construction uses one triple, one low and p additional full words. This is a counting comparison with scalar decoders of that pair. It places no lower bound on arbitrary proofs that have other information, use a joint domain, exploit the model or need only projected predicates.

## Commitment cost

The upper key uses several short linear sources. At j=3,…,6 split u into two pieces of at most six bits. Center both pieces, v and J. The [observed six-bit profile at height 2²⁰](../observations/O0240-weak-pairs.md) has four stationary residues and a common multiplier candidate with mass 62 and cap 32767. Radix 65536 has room on these bounds. Require complete aligned words and the actual surviving multiplier. At j=7,8 use three sources of at most eight bits when alignment permits. These conclusions require the weak certificate and correct matching. Fresh tuple trials are a different option. Price the plane layout, filter, class separation, exact histogram, terminal and Akita opening. One dictionary replaces the union of typed upper shapes for one fixed j. The implicit lows and extra full digits retain a separate range domain.

[F3668–F3674](../Akita/DirectionCover.lean) and the [axiom audit](../../bench/akita-opening-chain/results/direction-cover/axioms.log) establish the interval, integer and counting results. The number of committed planes and the price of projected checks remain open.
