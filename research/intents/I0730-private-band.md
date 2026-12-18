---
id: I0730
from: [I0620, I0636, I0723, I0724, I0729, F4224, F4225, F4330, F5482, O0327, O0345, O0381, E05237, E05238]
keywords: [private band, hidden stride, quotient splitting, normalization, prefix product, sparse exceptions, row sumcheck, verifier scaling]
---

# Can an ordinary normalization row disappear from both wire and reader?

In [O0327](../observations/O0327-direction-slack.md) and O0345 the normalization retained an interval label. The 4B direction uses d=B+(2ᵏ−1)c with B=65536. Use spare checked words at the existing signed commitment. Hide the choice of band as well as the cuts, divisor, inverse and energies. Keep the [integer function](I0723-uniform-poles.md).

## Certificate before any challenge

First take 8≤k≤20, first(k)<c≤B, a=d−(2ᵏ−1), no predecessor jump. The first stride is 1+ceil((32768·2ᵏ−B)/(2ᵏ−1)). Bind 13 one-hot bits, j=c−1, j−first(k), floor(c/2), d and a field representation of 1/c. Use an independent boolean check on c mod 2. All physical limbs are unsigned 16-bit words in the early range proof. Retain an explicit sparse list for other rows and a separate signed height correction list in all bands.

For R=2560·radius², N=∑H² and C=∑H(X−dH), use the unchanged cap and ε=2560·4295·2⁴⁸. With Q=cap−N take

    V = d(R−N)−2C−P
    W = (2d−a)N+2C−aR+G
    P ≥ ceil(ε/d),   G ≤ floor((ε−1)/a).

The two inequalities suffice including equality and strict predecessor. Avoid multiplying numbers whose product exceeds the field. For t=d or a and M=2²⁴ choose ε/M=t·h+v. Express the cut as Mh+l. Require d·l=Mv+r on the passing side and Mv=a·l+r+1 on the failing side, with separate h,l,v,r. Use two overlapping digits at stride 511 for h,l and three at weights 1,2¹⁶,2²⁰ for v,r. For Q take stride 1024. V and W reuse the four overlapping digits of F4225. Establish the lifts including |C| only after the projected equality for N. Check coverage independently.

## One reduction on stage and time

Use one random equality projection on the rows with two independent scalar multipliers for b and g in I0724, and a fresh z. In the row check use N=cap−Q and C=(d(R−N)−P−V)/2. Impose V+W=(d−a)(N+R)+G−P. Replace the known linear prefix terms by three row projections of H against the prefix channel, H against the range channel and the low residue against the range channel. Use real signed height corrections in the first two. The bank and jump entries stay sparse. The row scalar form has individual degree at most three if the public time products are folded as precomputed arrays.

Use a fresh row point and independent test coefficients after the matrix work. Prove one total on the 17 row variables. Feed all terminals, including the signed words of the algebraic inverse, back to the same trace check with fresh independent coefficients. The hidden scales and the chosen fallback must already be fixed at the first commitment. Zero-fill the 55 spare stages and check which side of every equation uses the live mask. Group the witness words in slots indexed by an entire stage axis. The reader should require a sum of time and stage lengths plus the actual sparse events for this part. Measure the full packet, GPU work and reader including unrelated tasks separately. Worst-case fallback and public input size still matter.
