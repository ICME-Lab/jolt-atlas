---
id: I0243
from: [I0001, I0103, I0144, I0159, I0174, I0227, I0230, I0235, I0239, I0242, O0089, O0090, O0091]
keywords: [virtual low digit, rotation, common model point, range check, dyadic table, GKR, projected product, signed shift]
---

# Can a virtual low digit share one Akita model opening across all products?

[FlashProve §11.2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L379-L385) leaves the low 16 bits out of the commitment. The [earlier QK control](../../bench/akita-opening-chain/flashprove-qk.md#reduction) first sums over heads and pulls the pair coefficients through the public rotation. Test these ideas together for the 373-polynomial Akita model. The objective is to retain only the high part of the remainder and still verify all model products at one common point.

For product P, wide result y and shift k, write L = P + 2ᵏ⁻¹ − 2ᵏ y − 2ᵇ H. For k ≤ b omit H and check L in [0,2ᵏ). Otherwise check L in [0,2ᵇ) and H in [0,2ᵏ⁻ᵇ). These checks assume the inputs of P, the quotient and the high part are already fixed. Require integer bounds before inferring the shift from the field equation. Compare the number of stored digits, table entries and occurrence checks at different b. The cost of a virtual low digit includes producing and proving its range lookup.

## Returning to the common row and time point

Suppose the range argument ends in a joint linear form on all low digits with the same time weights B and row weights A within each 1,024-row piece. The weights over pieces and layers are fixed. Move the quotient, high and constant terms to the trace side. For a routed down projection the two contributions must keep identical weights. For a router pad to 1,024. Handle a single output head separately or repeat its selected output in the time direction with equality weights summing to one.

Split row j = 128h + i into three head bits and seven channel bits. Combine the high head weights and all piece and layer coefficients into two 1,024 by 128 tables of raw products U and V. U includes the ordinary products and the factor 4,096 for Q and K in layers without rotation. V includes the Q and K products to be rotated. The remaining scalar is

    Σ(t,i) B(t) [a(i) U(t,i) + (C(t,i/2) a(i) + (−1)ⁱ S(t,i/2) a(i xor 1)) V(t,i)].

Here i/2 means floor division and a uses just the seven low bits. Use the [public transpose](I0174-terminal-weights.md) on Boolean positions. Extend the two whole public coefficient tables by multilinear interpolation. A single quadratic sumcheck over the remaining seventeen bits then leaves two scalar multipliers at the same new point. Absorb the multipliers directly into the model product reduction. Keep the original three high row coordinates. This step needs no division even if either multiplier vanishes. Check the equality with direct rotation, the terminal aggregation for both storage families and the actual Akita opening.

The range argument has to furnish aligned endpoint weights. Specify how the products and multiplicities are bound before the draws and how independent slots share points. Compare real data against a separately derived low and high split. Count any transient raw products, replay after the challenge, public coefficient work, hidden trace evaluations and occurrence proofs. Early diagnostic challenges do not supply this soundness condition.
