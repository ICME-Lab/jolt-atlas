---
id: I0268
from: [I0001, I0144, I0150, I0166, I0244, I0263, I0264, I0266, I0267, F0058, F0648, F0704, F1737, F1748, E02179, E02180]
keywords: [shared denominator, integer stride, overlapping intervals, parity, coprime digits, virtual lookup, Akita, low-bit quantization]
---

# Can two short range tests share one committed digit per channel?

[The two-window construction](I0267-shared-divisor.md) replaces four tests with two but uses both a signed start and a branch bit per coordinate. Look for a single affine high digit whose low remainder is virtual. The starting point is the overlapping digit intervals of [the norm construction](I0263-norm-sums.md). Permit the stride to vary between rows. A row may contain hundreds of channels but uses just one denominator.

## Image of the scaled interval

For nearest division with positive denominator M, set x=N+⌊M/2⌋−Mo. The output o is correct exactly when 0≤x<M, including ties at negative values. Use B=65536 for both lookups here. For integers t,S>0 choose 0≤u<t, q=⌊(B−1−u)/t⌋, 0<C≤B, gcd(C,t)=1 and 0≤δ<S. Bind one source k. Test the following two virtual field expressions against [0,B).

    h = tk+u
    r = Sx+δ−Ck

Each k from 0 through q gives a low interval of width B starting at Ck. The union is [0,L) with L=B+Cq. Thus exact coverage is equivalent to

    S(M−1)+δ < L ≤ SM+δ.

The right inequality alone precludes accepting a bad integer. The left ensures completeness. A shift exists exactly when |L−SM|<S. Take δ=max(0,L−SM). Encode a valid x with k=min(q,⌊(Sx+δ)/C⌋). A single signed 16-bit source holds k−32768. The [finite search](../observations/O0110-interval-stride.md) uses no inference samples.

## Why the field preimage is safe

An arbitrary field k could be fractional. First cancel k to obtain t(Sx+δ−r)=C(h−u). Lift this equation using only the tested digits and bounded row data. Coprimality forces t to divide h−u over the integers. This gives a genuine k between 0 and q. When B=4, t=C=2, q=1, S=1, u=δ=0 and M=6 the endpoint inequalities hold, but h=r=3 accepts x=6 via k=3/2. A check of the interval cardinalities alone misses this error.

[The proofs](../Akita/IntervalStride.lean) cover the image and endpoints, the obstruction, the lifts and the projection. The input bounds used for lifting are 0<M≤2²², |N|≤2⁴⁷ and |o|≤2²³. The half-denominator and row fields must all come from the same authenticated row as the channel. The [axiom report](../../bench/akita-opening-chain/results/interval-stride/axioms.log) records the theorem checks.

## Eight row lookups

Commit nine small fields t,u,q,d,m,δ,g,j,ε with offsets where required. Derive C=tm+d, S=δ+g+1 and p=(M−ε)/2 in the field. Charge each of the following to a typed multiset. Bind its counts before choosing tags and poles.

| Occurrences | Read | Allowed entries |
|---|---|---|
| 1 | (1+t,u,q,d) | 1≤t≤41, u in {0,B mod t}, q=⌊(B−1−u)/t⌋, 1≤d≤t coprime to t |
| 4 | m, δ, g, SM+δ−B−Cq | [0,B) |
| 1 | St−1 | [0,2048) |
| 1 | (j,ε) | [0,33) × {0,1} |
| 1 | p−Bj | [0,B) |

Use types 0 and 1 for residuals and exponential starts, 2 through 42 for strides, 43 for scales and 44 for parity. For a complete encoding take d=1+((C−1) mod t), m=(C−d)/t, g=S−1−δ and j=⌊⌊M/2⌋/B⌋. A dishonest choice could have C>B. The upper cap and coprimality still suffice. The row multiplications and the parity equation must themselves be checked.

## Projection and remaining work

Let v and o denote the value and output projected on a common normalized channel point, and k the corresponding high source projection. For coefficients A,H on 2r and h the per-row sum is

    Σᵢ eᵢ [2AS(vᵢ−o)+AS] + (Ht−2AC)k + A(2δ−Sε)+Hu.

Use the same A divided by two if the actual occurrence reads r. This identity applies to the selected maximum as well. Reuse the [mirrored rectangle and transposed scans](I0264-causal-maverick.md). The row checks also read M=Σᵢ eᵢ, with the same omitted contribution. Their coefficients can be added to the bracket. Keep S inside the row sum until its product has been reduced. The product of two multilinear evaluations usually differs from the evaluation of the product. The new row reduction, authenticated endpoints and padding determine whether this saves work in an actual proof.

On the 40-head example the nine fields fit in the 384 unused columns of plane 193 at each time. Shifting the zero-plateau remainder by −32768 permits 65536 residuals and 16364 starts. The final start must end at the same largest admissible difference. Keep 33912 positive rows. The three row types take 1028+2048+66 rows, for a total of 118954 below 2¹⁷. Count 264 lookups per 128 channels and five fewer full source planes. The 50.3125 live roles still occupy a padded 64-role product. Changing the layout or the table requires a fresh commitment schedule and domain. The sparse Q10 control already avoids dense upper words on some inputs. This comparison concerns the four-test starting point.
