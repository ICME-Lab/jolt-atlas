---
id: I0174
from: [I0001, I0117, I0143, I0148, I0150, I0158, I0159, I0160, I0169, I0172, I0173, F0406, F0784, F0785, F0787, F0792, F0793, F0795, F0798, F0920, O0024, O0034, O0037]
keywords: [verifier memory, separable coefficients, rotary embedding, RoPE, terminal point, time projection, weighted sumcheck, shared evaluations]
---

# Can the attention verifier wait for the terminal before evaluating public coefficients?

[O0037](../observations/O0037-setup.md) includes a second peak while public linear forms are live. [I0160](I0160-channel-cut.md) rearranges these forms on the prover. Here the verifier only consumes their terminal evaluations. The verifier reads each round polynomial before the next draw. It does not generate that polynomial from the coefficients. Preserve the round order, the root of the sum and every terminal relation. Do not supply a claimed future point or change the packet.

## One evaluation per distinct vector

Represent a linear term by its time vector, channel vector and scalar. Reuse a vector only after checking its exact contents. At the terminal evaluate each distinct vector with the final equality weights. Multiply the resulting scalars for independent axes. Retain the row-scale coefficient separately because it multiplies an unknown scale. Preserve each shifted quotient read and all the high-word and normalized row checks. Compare this calculation to the original little-endian folds with non-base coordinates and repeated inputs.

## Public rotation

[FlashProve §11.2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L855-L864) already first projects the cosine and sine tables by time. The earlier [Q/K investigation](../../bench/akita-opening-chain/flashprove-qk.md) and [decision log](../../decision-log/LOG.md#L483) describe the transpose. For Q10 the two channels of a pair are j and j+64. Co and Si are the actual signed entries of the registered table. For the earlier time weights a and final time weights b use

    Cⱼ = Σᵢ aᵢ bᵢ Coᵢⱼ
    Sⱼ = Σᵢ aᵢ bᵢ Siᵢⱼ.

For earlier channel weights c and terminal weights d, this pair contributes

    Cⱼ (dⱼ cⱼ + dⱼ₊₆₄ cⱼ₊₆₄) + Sⱼ (dⱼ cⱼ₊₆₄ − dⱼ₊₆₄ cⱼ).

The entrywise time product uses the same row index. It cannot be replaced by the product of two separate projections. Do not divide by an equality polynomial, which may vanish. Use both canonical coordinates of each extension weight with the original signed integers in [−16,16]. The sum is short enough to reduce only at the end.

The 128-plane calls of [I0169](I0169-packed-forest.md) on one tree share a low point and differ in their high weight. Count the distinct evaluations needed for all 28 layers. Keep cache scope within one request and one registered table. Measure actual wall time and footprint separately from the setup change. Check the original proofs in an independent process, including the high bits of local group claims.
