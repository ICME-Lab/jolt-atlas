---
id: I0717
from: [I0001, I0377, I0491, I0504, I0658, I0702, I0714, I0715, I0716, F3334, F3335, F3404, F3473, F5378, F5383, F5388, F5391, F5394, E05126, E05127, E05130, E05135, E05141, E05142, E05143]
keywords: [short projections, support randomness, finite differences, Boolean monomials, antichain, smooth decoding, factored masks]
---

# How few support bits can certify a short representative at every site?

The [direct binary masks](I0714-loose-directions.md) require a fresh bit per site and slot. The [four-answer approach](I0491-short-rectangle.md) can use row and column bits. Is there a common extraction lemma, and can we exploit other shapes with a much lower randomness cost?

Consider m permutations of the seed space for each target site. For every seed, a signed sum of the corresponding queries must cancel a fixed shift, remove all other positions and isolate the target with a signed unit. Then m short answers recover a representative of magnitude at most mK. If that representative does not exist, at least one of the m queries must fail for every seed. Average over the permutations and repeat with independent slots.

This is related to the disjoint query sets in [Trevisan's survey](https://cs.stanford.edu/people/trevisan/pubs/codingsurvey.pdf#page=22). The relevant combination needs a small integer lift in addition to linear recovery. Try the [Boolean coefficient formula](https://web.vu.lt/mif/s.jukna/boolean/bool-V7.pdf#page=62) on a family of monomials with incomparable supports. Include all response ranges and compare both enumeration and the cost of computing the weighted read.

## Exact form

[F5395–F5398](../Akita/LocalExtraction.lean) allow any finite seed space and any signed integral extraction using m permutations with coefficients ±1. Even when all replies are chosen jointly after all supports, the count factors across slots. The coefficient of the target may be a different sign at every seed.

For every d-element tag use the AND of its key bits and weight the site by half of a signed ±1 in the base field. Flip each subset of a target tag. With coefficients alternating by subset size, a different tag ignores at least one target key and vanishes. Exactly one flip activates the target and its jump has a short unit multiplier. The shift disappears as well. See [F5399–F5403](../Akita/TagDifference.lean) and [F5404–F5408](../Akita/TagQuery.lean).

With M bits per slot and N sites the only shape constraint for the full family is N ≤ binom(M,d), d positive. The bound at a wrong fixed coordinate is ((2^d−1)/2^d)^b for b independent slots when 2^d K ≤ 134217726. This uses the actual two-address map of the reply with unconditional radius K. [F5410](../Akita/TagPrice.lean) and [F5417](../Akita/TagTrial.lean) compose the count with the one-product comparison. The resulting local fraction is at most max(3/Q, ((2^d−1)/2^d)^b + 1/Q) on the stated finite draws, conditional on authentic fixed data.

For fixed signs, [F5415–F5416](../Akita/TagTrial.lean) need only 262656n ≤ 2L at n rows and honest radius L. [F5411–F5414](../Akita/AnswerPair.lean) distinguish the two radii. Two raw 14-bit words suffice via an affine map of stride 2^(14−d)−1 centered at 16383·2^(13−d) for 2 ≤ d ≤ 13, subject to that mass bound. The d=1 endpoint variant uses existing table outputs. The interval bound is sufficient and ignores the signs of the mask. The [Walsh question](I0718-walsh-choice.md) revisits this restriction.

At 255 rows the comparison between d=1 with 127 slots and d=2 with 306 slots saves roughly 150 times in independent support bits. The projected read may require many more operations than the raw randomness count suggests. These counts exclude the rest of the proof system.
