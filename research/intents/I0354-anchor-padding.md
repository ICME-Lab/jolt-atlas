---
id: I0354
from: [I0001, I0167, I0256, I0266, I0292, I0350, I0351, I0352, I0353, F2039, F2041, F2285, F2444, F2447, F2450, F2460, E02620, E02623, E02627, E02630]
keywords: [sparse excess, multiplicities, private padding, fixed-length list, heavy keys, histogram, anchor, signed digits, Akita]
---

# Can a short count at every key be complete for arbitrary skew?

A maximum multiplicity bound of N at every key is usually far above the average N/M. An empirical maximum is not a completeness bound. Fix a public B>0 and an allowed anchor a₀ in a dictionary of M keys. For honest counts nₐ write nₐ=Bqₐ+rₐ with 0≤rₐ<B. Bind only the small rₐ and a list of addresses containing qₐ copies of each a, with a fixed public length L=floor(N/B).

## Fill the list without a flag at each address

The extra positions are p=L−Σ qₐ=floor(Σ rₐ/B). Thus 0≤p≤min(L,M−1). Fill those p positions with a₀. No ordering, uniqueness, occupied flag or claim about the observed distribution is required. The original occurrence bag K satisfies

    K + Bp copies of a₀ = bag(r) + B copies of the padded list.

[F2463–F2467](../Akita/AnchorPadding.lean) give the decomposition, exact length and equivalent honest products. With P(K) the product of z−k,

    P(K) (z−a₀)^(Bp) = P(bag(r)) P(list)^B.

The exponent B applies to the list root. No expansion to B times as many leaves is needed. The [signed digit product](I0353-radix-product.md) can represent rₐ. A small [binary product](I0351-dummy-digits.md) of at most ceil(log₂(min(L+1,M))) positions can represent p. Bind these values before the draws. Balance public capacities by adding known dummy powers. This fixed shape alone gives no hiding guarantee.

## What a verifier must still establish

Every private address in the list must actually belong to the allowed dictionary. Otherwise B copies of a missing key and one occurrence of its address on the opposite side match exactly, as in [the deficit analysis](I0292-deficit-lookup.md). For an interval of rectangular length use two digits and check their smaller ranges. An arbitrary dictionary may need a different method.

The original occurrences are on the same side as the anchor correction. A malformed correction cannot cancel a real missing root on this side. With arbitrary field digits on both sides there may be matching fictitious factors, so a subset test alone does not certify multiplicities for another use. The exact counts argument requires the pure monomial target of [I0353](I0353-radix-product.md) or a separately authenticated correction. Include a complete fallback whenever the proposed layout has a cap below the one established here.
