---
id: I0315
from: [I0051, I0296, I0314, F0049, F2071, F2224, F2226, F2229, F2230, E02502, E02504, E02506]
keywords: [signed random walk, negacyclic ring, zero probability, lattice paths, central binomial coefficient, additive group algebra, prime64]
---

# Does a field projection count extra returning words?

Use the [finite-field balancing bound](I0314-balanced-walk.md) with S=2^(k+2) and the alphabet of signed monomials ±Uʲ for 0≤j<S. The field may be any target K of a unital ring map f from Fₚ[X] with f(X^S+1)=0. The modulus is p=2⁶⁴−59. Each step is a signed permutation on a negacyclic word before evaluating in K. A return in K might, in principle, have a nonzero integer count at some coordinate.

## Counting words without overcounting pairings

Write C(b,n) for the number of ordered length-n words of signed unit steps returning to the origin in 2ᵇ dimensions. Put a monomial at each unit step in the additive group algebra of integer vectors. The n-th power counts every ordered walk at its endpoint. For one direction the answer is zero for odd n and binom(n,n/2) otherwise. For the next dimension doubling, split the directions into two sets of equal size. Endpoints on different sets cannot cancel. Therefore

    C(b+1,n) = Σ₀≤ᵢ≤ₙ binom(n,i) C(b,i) C(b,n−i).

A pairing count alone can give several cancellation patterns for the same walk. This recurrence counts that walk once. The exact Cartesian denominator for independently selected steps is (2S)ⁿ.

## Passage to a field

The signed endpoint coefficients have magnitude at most n. Pair the coefficient at j with the one at j+S/2. If 2n²<p all paired sums of squares lie below p. By [F2071](../Akita/OrbitProjection.lean), the image of any nonzero such polynomial is a unit. This applies with one input set to zero. Thus an integer return and a return in the component are equivalent. For the general lemma supply p not dividing 2^(k+3) using the primality certificate F0049.

Assume an error fixed before the draw has a nonzero image in such a field and the encoded image has at least n nonzero coordinates. Assume n is positive and even. If

    C(k+2,n) · B ≤ (2S)ⁿ,

then tapes on which the entire projected check can be zero have fraction at most 1/B. It suffices for the accepted tapes to force the check in that one component. The remaining coefficients can repeat or be zero. The labels, including repeated uses of a given position, must be drawn independently in this experiment. These are application labels and do not modify a commitment's internal sampler.

[Theorems F2231–F2244](../Akita/LatticeReturns.lean) and [axiom checks](../../bench/akita-opening-chain/results/lattice-returns/axioms.log) give the recurrence, conditional return statement and signed monomial interpretation. The field map is an input. A valid full protocol must justify its existence for the discrepancy and supply the code distance and honest output bound. The integer premise in F2243 is kept explicit to allow independent verification of any numerical choices.
