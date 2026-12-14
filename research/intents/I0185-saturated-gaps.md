---
id: I0185
from: [I0001, I0125, I0144, I0145, I0149, I0150, I0158, I0159, I0163, I0169, I0172, I0179, I0180, I0181, I0182, I0183, I0184, F0325, F0646, F0647, F0651, F0784, F0825, F0949, F1040, F1047, F1054, F1102, F1116, F1119, O0001, O0012, O0043]
keywords: [saturated exponential, sparse exceptions, score gap, 33-bit, virtual scores, LogUp, nonnegative sum, Metal, Qwen3-0.6B]
---

# Can rare 33-bit gaps use the original two 16-bit words and the same Akita openings?

[O0043](../observations/O0043-score-bounds.md) exhibits large directed gaps on the local raw domain. A 33rd bit everywhere would affect 234,881,024 positions in a 1,024-row request. Only 2 of the 28 layers need it under the local bound. No overflow was observed in [O0001](../observations/O0001-attention.md).

[FlashProve](https://assets.claude.com/a492b1fea80e6dcfe4e908ed77bd44961f8c02c2.pdf#page=12) already exploits the zero tail of the rounded exponential. Keep the Q10 attention rule, its signed projection bounds and its exact integer table. The zero tail matters independently of the clamp. [Logup*](https://opencryptology.org/2025/946) and [I0180](I0180-slack-weights.md) support a linear change to the weights of a virtual indexed table lookup.

## Statement and order

Let G be a directed difference and B = 65,536. At an unmarked position keep G = BU + R. At a marked position bind a positive public shift δ before sampling any application challenge and use

    G = B(U + δ) + R,     U,R ∈ [0,B).

For 2³² ≤ G < 3·2³¹ use δ = 32,768. For 3·2³¹ ≤ G < 2³³ use δ = 65,536. The smaller gap remains at least 2³¹, hence both exponentials are zero. Permit δ = 1,008 for an overlap test on smaller saturated gaps. Require the registered e(j) to vanish for j ≥ 63 whenever marks are present. Add B times the sparse multilinear evaluation of the shifts to the projected gap equation. The selected maximum remains omitted in the upper half. Admit only live addresses. Use the physical mirrored address for the high-row replacement.

It is unsound simply to accept the shifts. A true saturated gap could be moved to a small U with nonzero exponential. For the common lookup, sample β after the ordinary range points and before committing C. Replace each live weight wᵢ by wᵢ + βmᵢ for public bit mᵢ. Include the added term in the input fractions and table residues. Leave the claimed application sum unchanged. For valid keys its extra term is

    β · Σᵢ mᵢ e(floor(Uᵢ/16)).

The sum of the marked integers is nonnegative and below the characteristic. If any term is positive it has a nonzero coefficient. An incorrect equality on the already bound application values can then hold at only one β. Check the case of an invalid lookup key separately. Its selected fiber either contains a mark, giving a nonzero slope in β, or retains the polynomial from F1047. Analyze choices of C after β and the independent μ and z that follow. Do not claim end-to-end security from this calculation.

## Execution and exposure

Encode the sorted position and shift class together in four bytes per mark. Keep the existing files unchanged on the empty support. Use a 32-bit escape during capture and reconstruct two exact dot products just for a sentinel. Include the valid endpoint 2³²−1. Check the shifted gap on the CPU and GPU inputs, including a relocated winner. Keep the optimized four-layer fraction source. Apply the marked numerator additions to its first curvature and first folded layer without materializing a dense weight table. Account for the verifier's two extra sparse evaluations.

Test both an honest marked packet and fresh incorrect witnesses. Replay a public proof independently, check that support changes affect its binding, and count the bytes on a real request. This is an unmasked option and reveals a position and a shift class. In the dense case the support would be expensive. No slot capacity or context limit is removed just by widening the local gap.

F1120–F1136 prove the integer decoding and saturation rule. The adaptive bad-set arguments require the shift class and positions to be fixed before the fresh mark challenge. F1124 and F1130 explain what fails without the support and order constraints. See [the formal statements](../Akita/SaturatedGaps.lean) and [the axiom audit](../../bench/akita-opening-chain/results/saturated-gaps/axioms.log).
