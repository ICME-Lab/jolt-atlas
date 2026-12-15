---
id: I0318
from: [I0297, I0314, I0317, F0045, F0046, F2255, E02508, E02512, E02513]
keywords: [honest completeness, signed shift, conditional energy, moment generating function, Walsh transform, Chernoff, short digit]
---

# Can a random shift use the average energy across lanes?

[The sign-only estimate](I0297-adaptive-orbits.md) conditions on the shift positions. Selecting a separate worst lane for each transformed input can lose much of the benefit of [Walsh energy](I0317-walsh-distance.md). For a fixed tensor, exploit a uniform independent choice of a shift and a sign at each encoded position.

## One coefficient

At one output lane a negacyclic rotation visits each input lane once. Its wrap changes only the sign, absorbed by the independent sign choice. Write xᵢⱼ for the possible values at position i and lane j. If |xᵢⱼ|≤M with M positive and the mean of all xᵢⱼ² is at most ρM², put

    A(M,ρ,t) = 1 + ρ(cosh(tM)−1).

The mean exponential for a row is the average of cosh(txᵢⱼ) across lanes. In the positive series for cosh(tz)−1 every power of z is at least quadratic. Bound every power after the first two by M. This gives the chord in z² joining 0 and M². Sum over all positions and lanes, then use arithmetic–geometric mean across the independent rows. The normalized product for n rows is at most A(M,ρ,t)^n, even with zero rows or uneven energy.

For n and m independent draws from two populations (M,ρ) and (N,σ), and t≥0, the absolute coefficient exceeds or reaches L with probability at most

    2 exp(−tL) A(M,ρ,t)^n A(N,σ,t)^m.

For k digits bounded by c in blocks of b, use (c,1) for kr direct shifts and (bc,1/b) for ks unnormalized transformed shifts. If exact division by d is available, replace bc by bc/d and use the same 1/b. Any padding must enter the caps, energy and cardinalities. Tighter certified statistics are allowed. A cap chosen after seeing the shift tape does not meet the fixed-tensor hypothesis.

## Scope

[Theorems F2262–F2268](../Akita/OrbitMoments.lean) and [axiom checks](../../bench/akita-opening-chain/results/orbit-moments/axioms.log) work on the finite tapes for one individual coefficient. A union bound across a specified number of outputs requires no independence between them. Sampling a fixed number of distinct lanes without replacement is a different distribution. This bound alone does not price an adaptive retry, prove that a fraudulent tensor is short, or establish binding for the derived commitments.
