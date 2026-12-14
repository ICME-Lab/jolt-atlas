---
id: I0081
from: [I0009, I0029, I0070, I0078, I0079, I0080, F0118, F0164, F0168]
keywords: [shared challenges, tagged errors, sumcheck soundness, statistical distance, Akita transcript]
---

# How likely are we to miss multiple errors sharing the same row challenge?

See the [local bound in Lean](../Akita/Tagged.lean). Fix the initial error tables in advance through D, W and the auxiliary values. Map each table’s coordinates injectively into the common coordinates and multiply each table by an independent coefficient. We can set all other coefficients to 0 and select a Boolean point witnessing an error in one table, so the mixture is a nonzero polynomial. Its total degree is at most the largest table’s variable count d plus 1. Two independent axes within one table must never share a coordinate.

Each subsequent round may adapt to earlier challenges. A false sum can become true only by drawing a root of a nonzero difference polynomial. Subtracting a short sum partway through requires binding its value later at exactly the same point. Assuming correct openings, n rounds of degree 9 each give a combined bound including the initial stage of (d+1+9n)/q. Here q=(2⁶⁴−59)².

Add 2⁻¹⁶¹ per message under [Akita’s challenge conversion specification](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-transcript/src/proof_stream.rs#L685-L723). The first-layer experiment has d=n=21, giving 211/q+25/2¹⁶¹. Even at 24 variables, 241/q+28/2¹⁶¹ is below 2⁻¹²⁰. See the [bound check](../Akita/Tiled.lean). Draw 30 coefficients in one call. For the digit width test, we separately verified that the nonnegative sum is at most 268,435,456 for up to 2²⁴ cells.

This bounds the interactive arithmetic component. It excludes Fiat–Shamir attempts, conditions for extracting fixed tables, Akita’s computational assumptions and agreement between the implementation and equations.
