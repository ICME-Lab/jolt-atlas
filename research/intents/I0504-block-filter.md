---
id: I0504
from: [I0001, I0147, I0161, I0170, I0394, I0460, I0461, I0462, I0491, I0492, I0500, I0503, F0431, F0534, F0946, F2662, F3160, F3168, F3335, F3337, F3338, F3403, O0203, O0204, O0211, E03553, E03557, E03561, E03562, E03563, E03564, E03565]
keywords: [loose range, signed representative, disjoint lanes, binary projection, Freivalds, row alphabet, subset sum, Q10]
---

# Can one projection replace both filters on arbitrary field entries?

The [ordered filter](I0503-ordered-filter.md) uses a bounded numerator. Its disjoint slots allow a different argument when no such numerator is available. The [older general test](I0491-short-rectangle.md) uses four possible answers and two random axes. We can use two answers, one random axis and one common response covering X and Y at every step. Pay for more row weights, which can be expensive for a verifier.

## One row symbol

After binding R over the base field, index it by rows i and m lanes j. For each row independently draw a uniform symbol fᵢ from an alphabet of size M. A symbol determines a signed word Cᵢ(fᵢ) of length b. For any two different symbols there must exist some slot u where their digits differ by exactly one in absolute value. Independent random row signs fixed before the draw and ordinary binary words suffice. Require short signed integers y with |y|≤K throughout

    yᵤⱼ = Σᵢ Cᵢ(fᵢ)ᵤ Rᵢⱼ    in the field.

Suppose Rᵢⱼ has no representative of magnitude at most 2K. Fix the other rows' symbols. Two passing choices for this row could use completely different responses. Subtract them at a differing slot and lane j. Their signed difference or its negative represents Rᵢⱼ and has magnitude at most 2K. Therefore at most one symbol passes. This covers the event that a short response even exists, at cost at most 1/M. Neither the exponent of a denominator nor a convolution bound enters this step.

Bind y before drawing independent dense vectors w and v, of lengths b and m, over an extension of size Q. Lift the field images and check

    Σᵤ wᵤ Σⱼ vⱼ yᵤⱼ = Σᵢ (Σᵤ wᵤ Cᵢ(fᵢ)ᵤ) Σⱼ vⱼ Rᵢⱼ.

Use [F0946](../Akita/Reciprocals.lean) on the fixed difference when no short answer exists. [F3404–F3408](../Akita/BlockFilter.lean) give an ideal error at most 1/M + 2/Q. This is conditional on authenticated scalar reads and the correct embedding. For example, M=2¹²⁸ and Q=(2⁶⁴−59)² give a combined bound slightly above 3·2⁻¹²⁸ before other errors. A longer alphabet and independent vector pairs on the same response are possible. The count assumes independent symbols. Generating a single seed and expanding it is a different assumption. For an honest overflow retain an exact path covering all sites without drawing another support.

## Compute both sides

Split a dense binary word into chunks. For every chunk of e bits accumulate the signed m-vectors in 2ᵉ buckets indexed by the labels. Sum the odd buckets for the lowest slot, then replace consecutive pairs by their sum. [F3409](../Akita/BlockFilter.lean) gives the recursive step for the other slots. This takes one vector add per row, then 2(2ᵉ−1)−e further vector adds including the final pair. For the transpose store the weighted sum of all set bits for each label. Extending by one bit copies the table and adds its weight to the upper half. Combine one table entry per chunk per row. Larger chunks reduce passes and increase scratch.

For [Q10 normalization](I0492-low-energy.md) set K=62947326 so 2K equals the previous loose bound of 4·31473663. Keep the same high corrections, exact fallback and energy checks as needed. The [group test](I0500-group-energy.md) can restore a canonical decomposition at additional cost. A public response discloses linear information. A private variant needs a commitment and proof of the bounds. Combining many planes into the row axis also changes how the read reaches Akita. A random vector across every short row need not align with a single multilinear point. Count this before claiming an overall gain.

See the [axiom audit](../../bench/akita-opening-chain/results/block-filter/axioms.log).

On the [original histories](../observations/O0216-block-filter.md), m=128 used 65536 public bytes on p1001, compared with 1108536 for the previous lists. The [energy guard](I0505-energy-guard.md) removes the previously needed low-energy projection for this application. The width is still an open trade. Smaller m reduces disclosure and increases the cost of drawing and applying row weights.
