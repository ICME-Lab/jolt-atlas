---
id: I0369
from: [I0001, I0167, I0186, I0266, I0367, I0368, F2537, F2538, E02677, E02686, E02688, E02690, E02691, E02692]
keywords: [frequency spectrum, occupied exponents, Elias gamma code, public metadata, Pippenger, count distribution, dyadic quotient, integer partition]
---

# Can a full-count window have a small description for arbitrary skew?

Write S for the strictly positive frequencies that occur and mⱼ for the number of keys with count j. Put N=Σⱼ j mⱼ. Assume all lengths are positive on S. The [permuted dictionary](I0367-frequency-classes.md) also has M−Σⱼ mⱼ zero-frequency rows. The one-window bucket construction does not have to visit every integer between zero and the largest frequency.

## Number of occupied states

At level h let rₕ count the distinct positive quotients floor(j/2ʰ). For each quotient q at least one class costs at least 2ʰq occurrences. Therefore

    rₕ² 2ʰ ≤ rₕ(rₕ+1) 2ʰ ≤ 2N.

One possible sparse product circuit starts with each occupied bucket root Pⱼ. For the current indices v, keep T=∏Pᵥ and W=∏Pᵥ^v. The children contain the even and odd v with their indices divided by two and rounded down. Then T=T₀T₁ and W=(W₀W₁)²T₁. A missing child has unit products. At most one zero-quotient state per level is additional. This counts the states of the exponent reduction above the bucket roots. It excludes the M dictionary leaves, N occurrences and the proof of wiring.

Any nonnegative integer sequence satisfying cₕ²2ʰ≤2N has partial sums at most 4 floor(√(2N)). For L=floor(√(2N)), both c₂ᵢ and c₂ᵢ₊₁ are at most floor(L/2ⁱ). Sum by telescoping 4 floor(L/2ⁱ). This argument is uniform over all finite depths.

## A direct prefix code

Send pairs of positive integers in increasing order of j. Use the gap gⱼ from the previous count (initially zero), followed by mⱼ. For an integer a>0 send floor(log₂ a) zero bits followed by its usual binary representation. Decode pairs until the running mass is N. Infer the zero length from M. Require the public bounds, exact final mass and canonical padding. No pair is needed for N=0.

At bit level h, lengths at least 2ʰ require distinct positive j, giving the same bound on their number as above. For gaps reaching 2ʰ, the corresponding j have distinct positive quotients at that level. Therefore either sequence has at most 4 floor(√(2N)) binary digits in total. The full code takes at most 16 floor(√(2N)) bits. At N=2²⁶ this conservative bound is 185,360 bits, already larger than the [binary table proof](../../bench/akita-opening-chain/research/binary-trace/binary.py). Compare actual shapes before choosing a transcript.

The square-root order is necessary for a public description of the exact spectrum when M is sufficiently large. Take k with M≥k+1 and N>k(k+1)/2+k. Choose any subset of 1,…,k and include each selected frequency exactly once. One further row takes up the remaining mass and has frequency greater than k. Fill the rest with zeros. These 2^k spectra require at least k bits in the worst case. This does not lower-bound protocols that hide the spectrum, admit several encodings or use an already authenticated source.

See [F2545–F2550](../Akita/SpectrumSize.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/spectrum-size/axioms.log).
