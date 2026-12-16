---
id: I0524
from: [I0001, I0115, I0216, I0249, I0321, I0472, I0473, I0507, I0516, I0521, I0522, F0049, F2277, F2278, F2281, F3197, F3199, F3236, F3237, F3238, F3239, F3242, F3245, F3248, F3249, F3473, F3512, O0188, O0234, E03356, E03677, E03686, E03689, E03690, E03691]
keywords: [Akita, weak opening, deterministic tag, base field, interval lookup, typed residual, histogram, coefficient packing, variable width]
---

# Can a weak opening distinguish interval widths on one ordinary product tree?

The [ladder](I0522-radius-ladder.md) needs a k-bit upper digit for 1≤k≤32 and an implicit full low word. A field value need not have a short signed representative. A misplaced dictionary match can then be explained by changing the value by a large type displacement. Revisit [deterministic tags](I0321-anchored-tags.md) using the [weak opening](I0472-packed-division.md) on only the early digits.

## Key map

Use signed representatives, subtracting half the unsigned alphabet size. At k≤16 store the k-bit digit. For k>16 use one 16-bit low digit and a (k−16)-bit upper digit. Recover the unsigned digits before forming the implicit low word. Use type 0 for any full word and type t for t-bit digits with 1≤t≤15. Allow signed r in [−2¹⁵,2¹⁵) at type 0 and [−2ᵗ⁻¹,2ᵗ⁻¹) at a positive type. The total is 131070. Account for any extra padding separately and force zero multiplicity on invalid keys.

With K=2³² use the base-field key v+Kt and table entry r+Ku. Bind the requested types from the validated public or authenticated choices before any comparison challenge. The two-pole [histogram method](I0216-two-points.md) still needs exact counts, a field checkpoint and a sound matching step. Assume a match at every occurrence. Then v=r+Kδ modulo P with δ=u−t. A free type-1 value v=−K and a free type-0 value v=K can trade the two entries with r=0 even under the correct total counts. Secure the requested positive types first.

## Two ways to recover the type

For each complete physical coefficient word with early digits, assume a weak product [α]v=[Z] in the negacyclic ring modulo P=2⁶⁴−59. Require nonzero α, ‖α‖₁≤255, ‖Z‖∞≤1108343775 and length 2^(d+2). These bounds cover the [six earlier standalone schedules](../observations/O0188-small-norm.md). Check the actual common multiplier across aligned response digits, word packing and padding again for any new schedule. Every coefficient needs a match or a separately justified representation of the same form, for example a fixed zero with δ=0. The multiplier need only agree inside the word and its gadget digits.

Allow |δ|≤2²⁴. Let * denote integer negacyclic convolution. The product congruence lifts because

    255·(32768+K·2²⁴)+1108343775 < P.
    Z = α*r + K(α*δ).

The difference Z−α*r has absolute value below K in every coefficient. Thus α*δ=0. Since P is 5 modulo 8 and 255²<P, [F3239](../Akita/PackedDivision.lean) makes [α] a unit already at P. Consequently [δ]=0 and each bounded displacement is zero. The implication belongs at the [surviving root certificate](I0473-weak-checkpoint.md). It need not hold on an arbitrary field candidate.

Alternatively include the requested positive types in a [centered filter](I0516-centered-lanes.md) with signed bound below 2²⁷. Then |r−v|<134250496<K and the field separation suffices. Include its projection, rejection probability and soundness cost. An extension-coordinate tag independent of the base field can dispense with both preliminary bounds if its leaf arithmetic is affordable.

## Leave the low word implicit

Require the total number of positive-type matches to be at most the number of positive requests. This is one integer inequality on the multiplicities and the schedule. If checked in a field, lift the sums first. Every positive request already consumes a positive match of the correct type. There is none left for the implicit low words, whose own representatives can now be recovered. This also handles early full words outside the secured blocks, provided their keys are fixed before matching. It gives the intervals needed for the [integer prefix](I0523-folded-prefix.md) without first assigning the implicit lows an independent bound.

[F3524–F3529](../Akita/WeakTags.lean) and the [axiom audit](../../bench/akita-opening-chain/results/weak-tags/axioms.log) establish the implications. The remaining cost comparison includes early occupancy and scatter, table size, the count test, proof of the matches, bindings of the interval splits and the final projection. No PCS extraction, secure transcript composition or timing follows from these lemmas.
