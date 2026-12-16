---
id: I0449
from: [I0268, I0398, I0417, I0446, I0447, I0448, F1749, F3039, F3040, F3041, F3042, F3045, F3046, F3050, F3051, E03162, E03166, E03173, E03177]
keywords: [Gated DeltaNet, radius crossing, pivot, plateau, overlapping intervals, virtual remainder, projected read, RMSNorm]
---

# Can a pivot crossing avoid a second nonseparable read of the raw state?

The [radius sweep](I0446-radius-crossing.md) checks a final passing row and the change in one coordinate. That coordinate differs across rows and heads. A gather from the uncommitted raw read could cost another projected recurrence. Preserve the accepted output and the original step q=65535. Change only the certificate.

## An exact-energy interval

Write E=Σzᵢ² and N=128·2048². At every time the component magnitudes are nondecreasing and their nonzero signs are fixed. Therefore every pair of times with equal energy gives the same signed vector. When E=N accept the whole row with ordinary [digit tests](I0447-radius-digits.md), even if the last passing time is later. Every intermediate time also has energy N. The original uniqueness of the last passing time still specifies a deterministic vector.

For E<N a zero pivot cannot cross. Its next square would be at most one. Let k=|z|≥1 at the pivot, d the larger divisor and Y=X+floor(d/2)−dz. Besides E≤N require N<E+2k+1. Write

    δ = floor(d/2)−floor((d−q)/2),
    c = q−δ on the positive branch, δ on the negative branch,
    L = qk+c,    J = d−L on the positive branch, 0 on the negative branch.

The next residual against the old z is Y+qz−δ. Under the proven d and k bounds, the two nearest-quotient tests amount to 0≤Y−J<L. This covers either sign at either parity, including the half ties. The lower bound k≥1 matters because c is only 32767 or 32768.

## Keep the same raw coefficient

Using B=65536, write

    Y−J = (k−1)h + (c−1)a + r,
    h,r in [0,B),    a in {0,1}.

The bit joins two overlapping intervals into one of length B+c−1. The outer stride ranges from zero to 23169, so the total length is B+c−1+(k−1)(B−1)=L. No restriction on the low word r changes with the pivot. At k=1 the stride vanishes and h can be zero. Bounding the reconstructed Y inside [0,d) lifts the signed difference in the field of order 2⁶⁴−59.

On the usual projected low word of F3051 add at most one scalar correction per row and head

    q(C h + m a − J − (k−1)h − (c−1)a).

Here C and m are the ordinary stride and middle factor. On short rows the ordinary m is zero. Supply the bit separately if the middle column is absent. The usual X coefficient is untouched, so the row and value factors of [I0398](I0398-delta-band.md) are sufficient. The scalar correction still needs a bound pivot, a valid sign and absolute value, a verified bit and authenticated selection from the early codes and high digits. Private selection is not free. The additional stabilizer coordinate, scalar checks, padding and proving time also count.

## Current assessment

[Lean proofs](../Akita/RadiusPivot.lean) and [axiom checks](../../bench/akita-opening-chain/results/radius-pivot/axioms.log) cover the reduced relation on bounded integers, its output equivalence to the original last passing time and the correction identity. This resolves the reason in E03173 to coarsen the divisor sweep. It leaves [the original direction bound](I0448-radius-direction.md) applicable unchanged. The certificate constrains the vector, so no other application can use the supplied time as the last passing time without another test. The remaining questions are input eligibility, efficient witness search and the cost of the discrete reductions.
