---
id: I0659
from: [I0001, I0057, I0184, I0443, I0444, I0454, I0468, I0486, I0521, I0644, I0658, F0058, F0158, F0544, F1114, F2885, F3020, F3028, F3098, F3099, F3100, F3197, F3307, F3325, F4422, F4425, O0358, E04687, E04693, E04694]
keywords: [integer projection, modular lift, Cauchy-Schwarz, conditional radius, arithmetic progression, shifted inner product, exact threshold, nearest alias]
---

# How much information about an integer projection is enough to omit a range proof?

The [proof graph](../observations/O0358-theorem-transfer.md) suggests separating a geometric calculation from its integer consequence. Given a scalar z, a known scale q and offset t, seek a representation of qz−t as an inner product of transformed vectors with squared energies at most U and V. The interface to the integer calculation is

    (qz−t)² ≤ H,    H = U V.

Keep H unrounded. The vectors can be original integer words, two diagonally rescaled vectors, orthogonal residuals or one reflected vector. On the reals the same calculation gives the usual radius bound.

## What the residue adds

Suppose the residue of z agrees with the integer candidate r modulo p. Assume p,q>0. If r is feasible, is it the only feasible representative exactly when

    |qr−t| < qp,    H < (qp−|qr−t|)² ?

The closer of r−p and r+p is the potential obstruction. Equality in the second test matters. The product qp can exceed the characteristic because this reasoning takes place over integers. Distinguish a condition checked by the verifier on registered constants from one that would need another proof about a hidden value. A congruence on z is required. A congruence on an arbitrary residual does not by itself define an integer quotient.

Compare with [F0058](../Akita/Parity.lean) and the [multiplied identity](../Akita/WeakDivision.lean). When the candidate is close to the center, the radius can approach one full period. A bound valid uniformly for all locations of the candidate still has to pay for the worst offset. Replacing a hidden bound by the claimed residue without independently verifying the bound risks circular reasoning.

## Result

[F4507–F4513](../Akita/CenteredLift.lean) establish the projected bound over ordered rings, the integer cutoff, the asymmetric lift and the exact neighbor criterion. For p=101, q=1, t=0, r=3 the integer radius can reach 97. At radius 98 the second representative −98 is feasible. This sharpness concerns the stated interval. A particular vector construction may rule out additional values.

[The independent reproofs](../analysis/transfer/Recheck.lean) use each imported statement as a target type. Run `lake env lean -DwarningAsError=true analysis/transfer/Recheck.lean` from the research directory after `lake build`. The check compares types at arbitrary universe levels, requires the new interface, rejects dependencies on any of the twelve original results through project declarations, and inspects axioms.

| Earlier statements | Information used in the replacement |
|---|---|
| F0058, F3197, F4422 | Distances of the two candidates to a common center |
| F1114, F2885 | Independent radii over integers or reals |
| F0158, F0544, F3020, F4425 | Products of squared budgets, with optional final integer cutoff |
| F3028 | Diagonal clearing of a common denominator |
| F3100 | [Reflection and chord](../Akita/BilinearUnits.lean) plus a late integer cutoff |
| F3325 | One scaled input and an unrounded product of energies |

The earlier proofs are retained. These tests show that the old statements fit the interface. They do not assert that this is the shortest library proof in every case. The interesting further application is a center independent of the input energy in F3100.
