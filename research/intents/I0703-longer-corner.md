---
id: I0703
from: [I0001, I0268, I0521, I0522, I0545, I0548, I0550, I0657, I0684, I0690, I0695, I0702, F1749, F3508, F3669, F3687, F3704, F3705, F3727, F4826, F5097, E04993, E04994, E04995, E04996, E04997, E04998, E04999]
keywords: [two strides, clipped quotient, Frobenius number, coin problem, overlapping intervals, longer final row, affine dictionary, discrete normalization]
---

# Can one extra corner cover every integer scale in a large interval?

A *shorter* last row in the [previous strided table](I0550-corner-stride.md) adjusted the two coefficients of the span. Try one entry *beyond* the ordinary rectangle. A 16-bit address admits 21845 complete groups of three with one point left. Assign the extra point to the last group. The clipped quotient f(s)=min(⌊s/3⌋,21844) and g(s)=s−3f(s) then give two integer coordinates from a single extra scalar function.

In one role the ordinary pairs should encode a direction and any ternary correction for the [previous divisor](I0521-discrete-radius.md). In the other, cf+rg plus a full ordinary low word should cover every biased residual of a given width d. These roles use different addresses and the same fixed function. Determine exactly when the projection works with nonnegative strides and what the single extra point changes.

For the general question, give M ordinary rows k entries each, then one row of k+1 entries. Allow any positive low width W. Characterize all full images of this table and the uninterrupted range of possible widths. Relate both endpoints to [the two-generator Frobenius formula](https://leanprover-community.github.io/mathlib4_docs/Mathlib/NumberTheory/FrobeniusNumber.html#frobeniusNumber_pair).

## Exact answer

[Theorem F5113](../Akita/LongerInterval.lean) gives the entire interval 109222≤d≤3340646626. The adjacent widths 109221 and 3340646627 are both impossible in this class. The result requires a complete 16-bit low and all 65536 address values, nonnegative integer strides, no scaling of the residual and no rejected entries. Other widths outside this interval can still be attained.

For example the first complete group has three members, the final one has four and the group index increases from 0 to 21844. The last point (21844,3) makes the excess width over the low equal to 21844c+3r. For a complete ternary rectangle with the same group indices it would be 21844c+2r, always even.

## Coverage and necessity

Let the last group run from 0 to p inclusive with p≥k. The address count is kM+p+1. Define f(s)=min(⌊s/k⌋,M) and g(s)=s−kf(s). [F5106–F5109](../Akita/LongerWord.lean) give the total decoding and the exact projection test. For strides c,r≥0, the numbers cf+rg+l with 0≤l<W fill exactly [0,d) iff

    r≤W,    c≤W+(k−1)r,    d=W+Mc+pr.

For sufficiency use the [overlap theorem](../Akita/LongerBank.lean), which also allows a shorter final group if it reaches the preceding endpoint. The first step to the second group forces the bound on c. The gap before the unique last point forces the bound on r when that group is longer. The upper endpoint itself forces d.

## A bounded problem becomes two unbounded ones

For any integers M,p>0, q≥0, C≥p−1 and R≥M−1 consider

    t=Mc+pr,    0≤r≤R,    0≤c≤C+qr.
    G=Mq+p,    T=MC+GR.

Write ⟨a,b⟩ for the set of nonnegative integer combinations of a and b. [F5100](../Akita/CoinCaps.lean) proves the equivalence

    t attainable    iff    t∈⟨M,p⟩ and T−t∈⟨M,G⟩.

Necessity follows by writing T−t=M(C+qr−c)+G(R−r). For the converse first take the lower solution with c<p. If r≤R it is already valid. Otherwise reduce the coefficient of G in an upper solution modulo M. It supplies a new r in [0,R]. Decreasing r only increases the required c, which is below its cap by construction. There is no coprimality hypothesis in this step.

If M,p are coprime, so are M,G. [F5101–F5103](../Akita/CoinInterval.lean) use the earlier [F3705](../Akita/CornerStride.lean) to derive the two conductors and sharp holes over the integers. With C=R=W and q=k−1, the entire interval is

    W+(M−1)(p−1) ≤ d ≤ W(kM+p+1)−(M−1)(G−1).

This applies for W≥max(M−1,p−1,1). A nonempty interval has an impossible neighbor at each end. In the ternary instance M=21844, k=p=3, G=43691 and 21844−7281·3=1. For the intended band one may set r=(−7281(d−65536)) mod 21844 and c=(d−65536−3r)/21844. Wider bands may need a different representative as in F5100.
