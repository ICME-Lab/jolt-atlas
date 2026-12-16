---
id: I0403
from: [I0053, I0231, I0303, I0306, I0310, I0311, I0318, I0382, I0387, I0391, I0402, F2155, F2156, F2266, F2268, F2700, F2701, F2702, O0133, E02800, E02801, E02803]
keywords: [Akita, pairwise independence, change of basis, public mask, second moment, finite field, E4M3, affine translation]
---

# Can we find an admissible representation of an already fixed mask?

In [I0402](I0402-fp8-mask.md) one 128-column public vector serves all E4M3 rows. Choose a representation of the same vector after the requested point has been fixed. Do not redraw that point or any native Akita challenge. The verifier checks admission, the encoding map and its inverse on public data. Fix all encoding choices in the transcript before requesting new challenges related to the product.

## Two passing forms with no extra registration

Write the 128 desired quadratic-extension weights as base vectors vⱼ=(xⱼ,yⱼ). Suppose that every two have nonzero determinant. Draw z uniformly in the base plane and use the base vector with entries z·vⱼ. F2703 gives two independent uniform base values at any distinct positions. This statement conditions on the entire requested vector. In particular it does not assume independent coordinates of a multilinear point.

For one degree take the centered support statistic from [O0133](../observations/O0133-fp8-mask.md). F2704–F2705 cancel all off-diagonal covariances. F2706 with gap D=32768−128μ and variance bound V=128v gives the upper bound V/(V+D²). Here μ and v may use the conservative single-symbol estimates from O0133, since a uniform base element needs only the 59/2⁶⁴ correction. Center at the true mean, then lower-bound the gap. Sum over all degrees for this one form. The bound is less than 0.254. No union over rows is needed.

More than 0.746p² passing forms cannot fit on a line. Select two with nonzero determinant. If searching, reject the zero vector first and then the span of the first choice. Each independent attempt fails with probability at most 0.254+1/p. F2708 recovers both original components after computing the signed products. The verifier can instead incorporate the inverse into the final scalar coefficients. This works because every weight digit represents a base-field scalar.

For a uniform seven-bit feature point over q=p², first exclude coordinates 0 and 1 at total cost at most 14/q. Each odds ratio r=t/(1−t) is then independent and uniform outside {0,−1}. Proportionality of two distinct entries means a product of odds with exponents in {−1,0,1} belongs to the nonzero base field. There are (3⁷−1)/2=1093 nonzero difference patterns up to sign. Fix all but one participating coordinate. At most p−1 of its q−2 options work. For p=2⁶⁴−59 the total exceptional probability is below 6·10⁻¹⁷. This calculation needs genuinely random extension coordinates. The public condition can be checked directly for any point.

## A fallback for arbitrary coefficients

For a base component xⱼ at j=−64,…,63 use xⱼ+a+bj with random base scalars a,b. F2703 still applies because the directions (1,j) are pairwise nonproportional. The same admission bound holds for every original vector, even all zero. Invert by subtracting aΣWⱼ+bΣjWⱼ per row and block, as in F2707. Register both moments once if this fallback is desired. Their absolute bounds are 29360128 and 939524096, requiring 26 and 31 signed bits or 0.4453125 extra logical bits per weight. Include authentication, actual packing and read costs. With pairwise distinct xⱼ the choice axⱼ+b with a≠0 requires only the zeroth moment.

A deterministic fallback without any moments uses two 64-wide groups. If the images are separately addressable already, zero one half of the public multiplier at a time. The result is twice the product volume. A change to the block catalog or separate proofs must be priced if the implementation cannot do this with the registered images.

## What is saved

For [the common-column estimate](I0311-model-mask.md), N source entries, two base components, 16 radix lanes, 128 columns and two bytes per product digit give N/2 product bytes before padding. Two 64-wide products take N bytes. The registration image volume is still 8Nh·16/P bytes with image rank h and outer block width P in that notation. The calculation does not show that a full opening beats a direct one. It relies on common public masks, verified finite weights and the conditional image construction. The probability concerns only finding a representation. Even a malicious encoder cannot substitute a different requested vector if both the transformation and its inverse are enforced and bound to the same product claim.

See [F2703–F2708](../Akita/MaskTranslation.lean) and [axiom inspection](../../bench/akita-opening-chain/results/mask-translation/axioms.log).
