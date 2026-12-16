---
id: I0514
from: [I0001, I0192, I0268, I0286, I0398, I0417, I0423, I0426, I0442, I0446, I0477, I0482, I0504, I0507, I0511, I0512, F1749, F1750, F1751, F2859, F2901, F3016, F3298, F3449, F3450, O0222, E03612, E03613, E03618, E03619, E03620]
keywords: [packed feedback, exact scalar rounding, interval stride, nonlinear return, weighted histogram, residue sublattice, diameter]
---

# Can the coupled words keep two independent nearest decisions?

The [clock comparison](../observations/O0222-pair-clock.md) found more than 260000 departures from scalar nearest at the very same innovation input. First separate the arithmetic problem from the cost of proving a lookup. Keep all four clocks, the post-write diagonal and the order of feedback.

## Why a full affine box fails

On any product of independent digits from 0 through B−1 an integer affine expression has span (B−1)Σ|wᵢ|. Its minimum and maximum occur at corners. If every point is valid and both extremes of [0,Bk) occur, then B−1 divides Bk−1 and hence k−1. This is impossible at 1<k<B. In particular, at ab=B, every point of a B³ box must be used by a deterministic decoder covering the B²ab possible remainder pairs for Ba,Bb. The obstruction excludes an exact *integer affine* return on this full independent box. An overlap, a nonlinear read, an additional constraint, a changed division or a sublattice invalidates at least one premise. [F3463–F3464](../Akita/PackedFeedback.lean) prove the span and divisibility steps.

## Return one low part

Use positive a,b with ab≤B. Choose positive strides C,H≤B and divisors D=B+(a−1)C and E=B+(b−1)H. Write the shifted residuals as

    r=m+floor(D/2)−D U,     s=l+eU+floor(E/2)−E Y.

Here l is the pre-write read and e the exact current coefficient. Bind U,Y and one centered source for y. Require y in [0,ab) and return t=y mod b. Put j=(y−t)/b. Check the two virtual words x=r−Cj and z=s−Ht in [0,B). By [F1749](../Akita/IntervalStride.lean), their image is exactly [0,D) times [0,E). Thus the innovation rounds independently. The query then uses that innovation even if e is not divisible by b. If a stride permits more than one witness, later arithmetic uses just U,Y. Lift both equations in integers before interpreting any remainder. Bound m from the prefix and U preliminarily by [a filter](I0504-block-filter.md), then bound l+eU using the actual current U.

At endpoint weights p,q on the two lows the required read satisfies

    b(px+qz) = b(pr+qs)−pCy+(pC−bqH)t.

A single weighted function on the middle key suffices. Fix the source before all endpoint randomness. The virtual lows are deterministic functions of those sources, so reduce them first. Use [the folded lookup](I0426-unit-columns.md) on y with an ordinary membership column and the drawn weight for t. Reject zero poles and charge the late table, both reciprocal checks and the terminal at its own point. A field projection alone gives no integer meaning to a bit. The ordinary column is needed even at zero return weight. A variable range ab<B also needs enforcement, for instance with a complementary endpoint, and cannot be replaced silently by [0,B).

When H=B and the integer s is known to be divisible by b, check z′=s/b in [0,B) and j in [0,a) directly, together with x. If the divisibility is not guaranteed, lifting s=bz′ forces it and honest completeness needs a fallback. This shortcut needs no nonlinear middle return. With a fixed small a use a dedicated alphabet or charge the common-range complement. The same integer constraint applies to any padded representation.

## Which divisors change?

The 31+17 pair has a=32768,b=2 and both strides B=65536. Both divisions stay dyadic. At 25+23 set k=2 max(1,g) for the gate code g, b=128 and H=B. Use a=k,C=B for the exact variable alphabet. For a constant alphabet use a=512 and C=ceil(B(k−1)/511). The increase in D is at most 510. This lowers the effective gate at positive g by a factor Bk/D, since ρ²=2²³/D as in [the rectangular clock](I0512-pair-clock.md). The key and drive still satisfy the same upper bounds. The scaled half-unit innovation allowance follows from √(2²³D)≤2²⁴≤M. This is a different recurrence with exact independent rounding for its own divisors. Use g=0 to suppress the input and key. It yields U=0.

A final control keeps the original [affine pair](I0512-pair-clock.md). For the old biases C₀,F₀ its innovation equals floor((m+C₀−a t₀)/(Bk)) with t₀=(l+F₀) mod b. Indeed the middle digit equals t₀ plus a multiple of b. Subtracting a t₀ leaves a valid remainder with a multiple of B and the low x. Taking C₀=Bk/2+a(F₀ mod b) makes this scalar nearest when b divides l. Taking C₀=Bk/2+B−a always retains upward ties but can advance other decisions. Neither change guarantees independent rounding of the query.

[F3459–F3462](../Akita/PackedFeedback.lean) cover the rectangle, its projection, the structured query and stride. See the [axiom audit](../../bench/akita-opening-chain/results/packed-feedback/axioms.log). The full soundness, evaluation work, key and query quantization quality and following normalization are separate questions.

The [coordinate test](../observations/O0225-packed-feedback.md) isolates exact ties but always has the structured residue. The constant-alphabet stride perturbs many active innovations. Test the cost of an exact variable-support representation before paying that quality price. Compare general directions with the same clock and exposure.

[Two translated banks](I0537-feedback-cover.md) remove the 25+23 variable-alphabet obstruction using three short coordinates. The [dense control](../observations/O0246-feedback-cover.md) contains both query residues outside the structured class and exact ties. The gate no longer needs to perturb the divisor for a fixed tuple alphabet.
