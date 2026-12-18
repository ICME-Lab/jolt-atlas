---
id: I0770
from: [I0436, I0611, I0753, I0754, I0756, I0761, I0762, I0767, F4135, F5600, F5658, F5666, F5700, F5701, F5707, O0414, E05443, E05444, E05445]
keywords: [anchored correction, odd total, attention, sparse labels, affine projection, causal key, unguarded lookup, scatter]
---

# Can the normalization check disappear into the choice of labels?

For one query fix the true current value e, preceding value f and integral mass M. The [odd rule](I0767-odd-total.md) can use the correction t=w−2e. The table permits 0, 2(f−e) and each odd integer in between. On the [saved final rows](../observations/O0414-odd-samples.md) the chosen t is almost always zero even where e is positive. Can the proof cost follow the number of corrections?

## Replace one entry

Every causal query has an earliest key a. Over the base field generate arbitrary current and correction matrices e and d using the same in-domain, same-head convention as [I0761](I0761-tile-tags.md). For a fixed row and C=2M+1 define

    tₖ = dₖ + [k=a] (C − Σⱼ (2eⱼ+dⱼ)).

The sum covers the entire ordinary head, including future positions. The base-field relation Σ(2e+t)=C is now an identity. The dense product must constrain both aggregate labels at every genuine gap and force the other orientation to zero. Its dictionary admits a relation with several correction choices per gap. Every valid t has a preimage with dₐ=0. A matching dictionary and the integer lift of F5707 imply the crossing. [F5732–F5739](../Akita/AnchoredCorrection.lean) establish the projection, raw preimage, factored contraction, conditional crossing, capacity and admissible relation bound. No free field value becomes an integer weight without a table check.

This projection changes only t. Keep the original diagonal output M Vdiag + Σeₖ(Vₖ−Vdiag) and all its rounding obligations.

## Split the reads

At a factored terminal let X,Y include the row and column weights and let α,β be the two slopes on e,t. Then the full dense contribution of this head to the label term is the sum over queries of

    C β X Yₐ + X Σₖ eₖ(αYₖ−2βYₐ) + X Σₖ dₖ β(Yₖ−Yₐ).

Yₐ is constant across queries of the same head. The physical key determines its head and orientation. The H anchor is packed column zero and the L anchor is the separate column T. For a terminal confined to one part, extend its column weights by zero to the other part. Count every independent factored point. Restore the constant term with its actual row weights.

On the current stream use query columns (−B Vdiag, B, X) and key columns (L, V, αY−2βYₐ), with L the constant on valid keys. For corrections use X and β(Y−Yₐ). Apply complementary tags to the columns for matching heads and zero extension outside the dictionaries. The extra mass test disappears. The value still needs the actual diagonal projection.

## Address budget

In an honest ordered fill, remove the odd unit at the pivot and write the remaining correction as weight-two copies at possibly repeated addresses. Their number is h=M−Σe. Even with a separate pivot the current support and all extra addresses together fit M+1 entries. No coefficient advice is needed for these two types of correction. The pivot has one known query per row. Zero or padded terms still require a precise convention. A variable number of corrections per row is a representation choice, separate from proving the row property.

Compare the cost of two short scalar lookups plus three-column current lookups with a single joined list. Include cut and address authentication, padding, separate points, the expanded dictionary, lifted gaps and the cost of QK. The projection does not remove the quadratic dense product.
