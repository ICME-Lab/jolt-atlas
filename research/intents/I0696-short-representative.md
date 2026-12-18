---
id: I0696
from: [I0001, I0268, I0446, I0548, I0657, I0658, I0684, I0693, I0695, F1749, F3039, F3687, F4756, F4764, F4768, F4853, F4881, F4891, O0367, E04684, E04685, E04687, E04901, E04905, E04906]
keywords: [normalization, Dirichlet approximation, short representative, signed half tie, uniform residual, exact comparison, common direction table]
---

# Can a shorter fraction remove all endpoint positions?

The [exact fraction with a translated interval](I0695-shift-cell.md) can require a dense directory even at an input without half ties. Test a different certificate for exactly the same rule. Approximate the scale N/D by a/b, where b is bounded by the width of a direction word. Avoid checking a second neighboring fraction. Seek a single residual alphabet at every position, with one joint table of the direction and a small signed offset. Investigate how much of the signed error E=bN−aD must be communicated and which prior integer bounds are needed.

The [Dirichlet bound in Mathlib](https://leanprover-community.github.io/mathlib4_docs/Mathlib/NumberTheory/DiophantineApproximation/Basic.html#Real.exists_int_int_abs_mul_sub_le) controls the error. Establish exactly which comparisons it preserves. Compare to testing an odd endpoint of a [Farey interval](https://webhomes.maths.ed.ac.uk/~v1ranick/fareyproject.pdf#page=8). A variable representative may be acceptable only if the output is uniquely prescribed.

## Exact transfer at the endpoints

Write N=2⟨X,h⟩, S=‖h‖², A=R², D=A+S. Take any positive representative a,b with E=bN−aD satisfying (2H+1)|E|<D at a checked |hᵢ|≤H. For either odd threshold z=2hᵢ±1,

    b(2D Xᵢ−N z) = D(2b Xᵢ−a z) − E z.

Every nonzero comparison on the right inside the parentheses gives the correct sign. At zero use −E z. For Y=b Xᵢ−a hᵢ, [F4892–F4897](../Akita/NearComparison.lean) yield the exact rule

    −a < 2Y < a
    or  2Y=−a and E(2hᵢ−1)≤0
    or  2Y= a and E(2hᵢ+1)>0.

For H=R and M=2R+1 take a denominator b≤M with (M+1)|E|≤D. For a valid positive scale, 1/R≤N/D≤C when ‖X‖²≤R²C². The lower bound uses a nonzero integer component and the trial axes. Thus 1≤a≤MC even when the original scale is below one. [F4898–F4902](../Akita/NearRatio.lean) show existence on the full domain. A reader with N,D can take the first b whose nearest a passes the weaker strict test and the public bounds. There is no need to transmit a second fraction. This prescription has a search cost.

## Two fixed tables

Use [F4903–F4907](../Akita/NearTable.lean). In the first table give every signed direction two slots plus one extra slot at zero, for exactly 4H+3 addresses. Slot zero gives e=0. At odd a all outputs e are zero. For even a the other outputs are as follows.

| Error | Slot 1 | Slot 2 at hᵢ=0 |
|---|---|---|
| E<0 | −sign(hᵢ) | 0 |
| E=0 | −1 | 0 |
| E>0 | −1 at hᵢ<0 and +1 otherwise | −1 |

Take Y=u+e with |2u|<a. All allowed offsets are safe, even if u is interior. The width of u is 2⌊(a−1)/2⌋+1. The direction and three mode-dependent outputs can be read as fixed columns with row-specific coefficients. The slots can be redundant.

Alternatively read the direction and its sign from 2H+1 addresses. Require 2Y=w+s and |w|≤r. At odd a set s=0. At even a take s=−1 when E=0 and s=sign(E)sign(hᵢ) otherwise. The radius r is a−1 except when a is even and E>0, where it is a. If hᵢ=0 and a is even, both endpoints are accepted at E>0 and neither at E<0. The parity of 2Y prevents an extra value on the wrong side. At E=0 an ordinary half-open key of length a also works directly.

## Integer recovery over one modulus

Take length 1024, R=8192, J=2⁴⁴, C=2³⁶, W=262656 and m=2⁶⁴−59. Require the upstream source to establish |Xᵢ|≤J independently. Check the direction alphabet and publish S−A with magnitude at most W and P=⟨X,h⟩ in [1,JW]. These ranges have 20 and 63 bits respectively before joint coding. Verify S and P modulo m. The raw direction bound gives S≤1024R². After lifting S, the mass squared is at most 1024(A+W)<(W+1)². Take the integer cutoff first and obtain |⟨X,h⟩|≤JW. The scalar comparison then fits by 2JW<m. Doubling both dot products at this point would lose the guarantee. The honest shell follows from [F4768–F4769](../Akita/RatioAngle.lean).

For the local test, the separate bounds on bX and ah leave too little room for the doubled expression. Reuse the [registered reflection](I0660-registered-quadratic.md) from the [dependency scan](I0658-theorem-transfer.md). At any B≥S and signed projection g,

    (D⟨bX−ah,g⟩−b(D−B)⟨X,g⟩−E⟨h,g⟩)² ≤ b² B² ‖X‖² ‖g‖².

This follows from the centered form of [Buzano's inequality](https://doi.org/10.1017/S0004972715001525) applied with the direction as the common vector. At B=S and a basis coordinate this gives

    D |Y| ≤ b A J + |E|R + b S · 32J.

These steps use only the exact totals, the boxes and the checked fraction. With |E|≤8207, D≥2A−W and S≤A+W one obtains |Y|≤4783503189396986571. Twice this plus MC+1 is 9568132347420292503, below m. Thus the doubled residual can be virtual, with no separately committed parity. See [F4908–F4911](../Akita/NearProjection.lean) and [F4912–F4916](../Akita/NearLift.lean).

[F4917–F4920](../Akita/NearPacket.lean) prove both directions for both presentations. Every allowed public choice gives the same accepted direction. The zero input has no positive-scale certificate. The reader presumes authentic table memberships and residues. This is an arithmetic equivalence. The two projections, the binding of all inputs and coefficients, Akita commitments, and any actual throughput or soundness budget need to be assessed separately.

## Comparison

The [synthetic controls](../observations/O0368-near-ratio.md) show why the directory-free option matters on dense rows and why it can lose on ordinary ones. The [shifted key](I0695-shift-cell.md) puts coefficient one on a wider independently bounded source and uses a short moment plus a further cross product. The short representative permits one common table without exposing positions and two public totals, but spends extra bits on b. The two methods also have different applicable scale ranges. Explore whether the direction residue modulo b can be shared with the low word instead of being determined twice.
