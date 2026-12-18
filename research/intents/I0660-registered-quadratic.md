---
id: I0660
from: [I0001, I0454, I0457, I0458, I0486, I0521, I0608, I0658, I0659, F0543, F3098, F3099, F3100, F3119, F3136, F3307, F4091, F4507, F4510, F4512, O0358, E04702, E04703, E04706]
keywords: [quadratic projection, activation range, registered center, Gram determinant, orthogonal projection, trace, normalization shell, interval lift, bilinear MLP]
---

# What if the model supplies the center of a quadratic bound?

[The dependency scan](../observations/O0358-theorem-transfer.md) surfaced three local results. F3100 bounded products of projections by reflection. F3136 bounded a signed quadratic form by its Frobenius norm. F3307 removed a direction from two vectors to bound a vocabulary score. Which of those directions can be removed from a matrix calculation using information available from normalization?

## A single pair of projections

For a row x let S be its squared norm. Suppose the registered upper bound is B. Write u,g for two columns, z=⟨x,u⟩⟨x,g⟩ and c=⟨u,g⟩. Can the old reflection at S be replaced by one at B? The target is

    |2z−Bc|² ≤ B² ‖u‖² ‖g‖².

A large positive or negative correlation would then move the center of the interval. The old [absolute bound](I0454-bilinear-units.md) spends the correlation again in its radius. For a weighted sum of products add signed centers and absolute errors. Keep the projections linear in the field. The output still needs a sound integer decoding argument.

## A whole quadratic form

Use a flattened integral matrix W for a registered combination of products. Let n be the width, T its trace and z=xᵀWx. The old [Gram certificate](I0458-signed-gate.md) charges S² ‖W‖² as a squared bound. Instead project W and x⊗x away from the identity matrix as in the [vocabulary argument](I0486-directional-cover.md). The target is

    (nz−TS)² ≤ (n−1) S² (n ‖W‖² − T²).

For |S−A|≤D we can use TA as the center by paying |T|D in the scaled units. Ask separately about a hidden S, an exact authenticated S, and a deterministic shell from integer normalization. A choice of method and constants that depends solely on the registered model and supported shell can be checked in setup. A query-specific projection needs additional authentication if it is used in the proof.

Both questions concern exact integer values of given forms. A replacement for a nonlinear activation requires a separate quality argument.

## What follows

[F4514–F4520](../Akita/RegisteredQuadratic.lean) prove both estimates. For the first, 2⟨x,u⟩x−Bu has squared energy B²‖u‖²−4(B−S)⟨x,u⟩². The deficit is nonnegative even at zero. A signed sum of such products pays the sum of the residual radii with absolute coefficients. A candidate in the same interval |2z−Bc|≤m is unique modulo p for m<p by [F4510](../Akita/CenteredLift.lean). This is a uniform sufficient test. [F4512](../Akita/CenteredLift.lean) can do better at a specified candidate.

For the second estimate, the squared norm of the identity is n, its read on x⊗x is S, and the squared norm of x⊗x is S² by [F3119](../Akita/FFNGram.lean). [F3307](../Akita/DirectionalCover.lean) gives the two residuals directly. A matrix proportional to the identity has zero residual. At zero trace there is only the factor (n−1)/n in squared width. If the norm is poorly known, paying for its variation can erase the advantage. Use the original bound as a control.

For a two-dimensional example take W with diagonal entries 102 and both off-diagonal entries 1. With S in [49,51], T=204 and 2‖W‖²−T²=4 the scaled error about 10200 is at most 102+204. Thus z lies in [4947,5253], a set of exactly 307 consecutive possible integer slots. The actual image can be sparse. This leads to the question of which part of that interval can influence a later rounding operation.
