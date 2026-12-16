---
id: I0448
from: [I0420, I0424, I0446, I0447, F2694, F2825, F2863, F3039, F3041, F3044, F3045, F3046, E03159, E03162, E03170]
keywords: [RMSNorm, direction, angular error, code energy, threshold, Gated DeltaNet, quantization]
---

# Is the direction from a discrete threshold close to real normalization?

The [one-coordinate sweep](I0446-radius-crossing.md) replaces a square root and reciprocal by a directly verifiable choice of a rounded vector. It treats earlier coordinates differently in each partial row. A uniform bound should include this change. Compare to the augmented real input with its [specified stabilizing coordinate](I0447-radius-digits.md).

## Integer discrepancy

Write d for the larger divisor, dᵢ for either neighbor, q=65535 for their difference, X for the 129-dimensional input and z for the accepted code. The target radius is R=2048√128. F3052 tightens the lower energy bound to

    R²−46338 ≤ ‖z‖² ≤ R².

If the pivot magnitude is at least 23170 its own square suffices for this lower bound. Otherwise the next step increases energy by at most 46339, and it exceeds the integer budget. Thus 0≤R−‖z‖≤1. This small strengthening matters because 2R−1 is just below 46340.

Use the true nearest error and the step mismatch separately. F3053–F3054 give

    16(Xᵢ−d zᵢ)² ≤ 5d²+80q²zᵢ²,
    ‖X/d−z‖² ≤ 46.

This charges the step against the actual code energy, avoiding a worst component bound times the head width.

## Angular error

Let X/d=ρu with u a unit vector, and r=‖z‖. A direct expansion gives F3055

    ρ‖z−Ru‖² + R(ρ−r)² = R‖z−ρu‖² + ρ(R−r)².

The triangle bound places ρ above 23000. Hence F3056–F3057 imply ‖z−Ru‖²<49. Deleting the stabilizer coordinate does not increase the distance. The root mean square over the 128 outputs after division by 2048 is below 7/(2048√128), about 0.00030211. These [theorems](../Akita/RadiusDirection.lean) and their [axiom checks](../../bench/akita-opening-chain/results/radius-direction/axioms.log) apply to any accepted crossing with the epsilon floor. Existence additionally uses the full energy bound.

## Current assessment

This controls the directional quantizer itself. For the output gate fixed, multiply a Euclidean error bound by the maximum absolute gain times gate product. A sigmoid is bounded while a SiLU gate needs an additional envelope. To compare with the original network also account for the change in epsilon, quantization of the value and query coordinates, and error in the recurrent state. The same-input theorem neither resolves those errors nor permits a claim about generated answers. It motivates checking whether the input envelope can be obtained cheaply and whether finding the pivot dominates inference.
