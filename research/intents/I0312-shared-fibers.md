---
id: I0312
from: [I0001, I0011, I0012, I0119, I0230, I0296, I0298, I0300, I0303, I0310, I0311, F0005, F0009, F0010, F2091, F2093, F2180, F2181, F2182, O0123, E02481, E02488, E02489, E02490, E02491]
keywords: [shared selector, Fold, pre-challenge state, rank, CRT, constant coefficient, nonlinear decoder, ring mask, common point]
---

# How many linear readings suffice when all groups share one selector per position?

The [whole-model comparison](../observations/O0123-model-mask.md) pays for every pair of weight and input digits and discloses inner images across the entire product. Consider an earlier short projection across positions. The [mixed-orbit construction](I0300-mixed-orbits.md) already permits such a projection. Determine the exact number of readings needed to share its selectors, even for a nonseparable coefficient mask.

## The experiment

Use the communication order below. The ring R is commutative. A position i identifies one source vector Wᵢ over groups j. Each entry can be a negacyclic word. A channel means a common linear form Uₖ on these vectors. Here k is a channel index, unrelated to the number of shifts in a selector.

1. Fix the known source, the queried mask X, any auxiliary inputs and the coefficients of U. The ring target is the diagonal sum v=Σᵢ Xᵢ·Wᵢ. The dot products use multiplication in R. A scalar application can ask only for the constant coefficient of v.
2. Before drawing a selector, bind Yᵢₖ=Uₖ·Wᵢ and require the specified decoding of Y to give the claim. Explicit transmission is one way of fixing Y. Authentication of two reads from a hidden table would require its own argument.
3. Draw independent cᵢ from an alphabet whose distinct elements have unit differences. The same cᵢ acts on every j and k. Obtain the known projected source Gⱼ=Σᵢ cᵢ Wᵢⱼ. Check the full ring equations

       Σᵢ cᵢ Yᵢₖ = Σⱼ Uₖⱼ Gⱼ    for every k.

For a fixed wrong decoded result and an honest right hand side, F2192–F2193 give loss at most the reciprocal of the alphabet size for the entire set of channels. There is no factor for their number. Reducing the equations to one scalar after the draw costs a separate check. The [short selector alphabet](I0296-orbit-projection.md) is one candidate. Retain the honest admission bound even though the selectors are correlated between groups. A union bound across coefficients requires only individual tail bounds. Authenticating the right hand side using [I0303](I0303-derived-commitment.md) still requires the registration and a way to bind the projected source.

## A diagonal query forces all cross readings

Suppose arbitrary source vectors are allowed. For any v and w indistinguishable by U, place v or w alone in position i and zero elsewhere. Recoverability of the query implies Xᵢ·v=Xᵢ·w for every i. Conversely, knowing X·v from U·v for every v suffices by taking the diagonal. No linearity of the decoder is needed. With unit-difference forks, an exact pre-draw state supplying every folded response for U must therefore determine

    (Xᵣ·Wᵢ)ᵢᵣ.

The argument still holds for a scalar target when scaled reads separate the ring. Equal readings of two inputs imply equal readings after scaling both by any r. Equality of the constant coefficient after the shifts 1 through S in a negacyclic power basis recovers every ring coefficient up to a sign. For this particular step closure under signed rotations suffices. The singleton argument and the counting step each need their own domain assumptions.

## Two different optima

Given an identification R=∏ₛ Fₛ with finite fields, let dₛ be the row rank of the mask in component s. The minimum common channel width is maxₛ dₛ, taking zero for an empty index set. Each component forces its own lower bound even with an arbitrary decoder, by restricting the sources to that component. For sufficiency choose a row basis for each component and pad all bases to the maximum. Assemble them by the given identification, giving X=A U and the decoder Σᵢₖ Aᵢₖ Yᵢₖ. A field decomposition must be justified for the intended arithmetic. No field assumption on the whole ring enters the projection argument.

The exact number of states needed to supply all the cross readings on arbitrary inputs is

    (∏ₛ |Fₛ|^dₛ)^(number of positions).

Use one arbitrary image element per component per position, with no charge for indexing complexity in this count. Every combination occurs because coordinates and sources are unrestricted. The result counts labels rather than a particular byte format or the proof size of a hidden commitment. For instance two equally sized fields with ranks 1 and 3 require three ring channels. The crossed readings need four field symbols per position. Storing three complete ring elements would cost six.

## Common point and the low-bit exception

At the [model terminal](I0230-single-root.md) a split of the common point into position bits and group bits gives Xᵢⱼ=λᵢ μⱼ after putting the orbit mask on the position side. This is one channel even with many panels or weight planes, provided their weights are included in μ and each physical position uses the same action. Multiple claimed panel answers need either distinct tests or a fresh mix after all claims have been fixed. Contract over the panel, group and digit dimensions first and send only one S-lane word per position. This changes the number of partials fixed before the draw. It does not move the final point earlier or remove the scan forming G. A late reduction at unrelated points need not have rank one.

For a short signed box, the fields can contain far more elements than each input alphabet. The componentwise test sources need not occur. The next question is how to use this restriction constructively for integer products, including the cost of decoding or proving the intervals.

[Theorems F2192–F2207](../Akita/SharedFibers.lean) and [axiom checks](../../bench/akita-opening-chain/results/shared-fibers/axioms.log) cover the algebra, conditional collision count and unrestricted optima. They make no claim about a Fiat–Shamir transcript, a deployed solver or actual speed.
