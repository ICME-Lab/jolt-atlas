---
id: I0474
from: [I0001, I0110, I0150, I0165, I0184, I0412, I0419, I0425, I0432, I0443, I0457, I0464, I0470, I0471, I0472, I0473, F1114, F2694, F2884, F3120, F3121, F3202, F3221, F3240, O0188, E00399, E03365, E03366]
keywords: [Qwen3-0.6B, query, key, raw projection, energy certificate, RMSNorm, RoPE, Gram matrix, spectral norm, integer lift, virtual projection]
---

# Can the query and key stay virtual until after position rotation?

[Older fusion](I0110-rotation.md) retained the first projection round. Apply [the virtual projection idea](I0443-virtual-swiglu.md) on the other side of the softmax. Keep the post-rotation integer q and k because all visible scores use them. Drop the raw projection source, its low residual, its separate magnitude check and any high directory on it. Statistical agreement of one-layer projections alone cannot select this change to the integer function.

## Signed head arithmetic

Use the [single-remainder normalization](I0471-small-norm.md) for a hidden row of 1024 integers. For one head register the 128×1024 integer projection W at a positive scale b. With integer normalized hidden row Y define

    Z = WY,     S = Σ Zⱼ²,     D = 32 S + 4295 b².

The g26 units apply the Q8 head gains and Q8 phase together. A rotated coordinate has two signed registered products a and c. Its unrounded target in attention codes is (a Z₁+c Z₂)/(128√D). Using the same b in both terms of the radicand preserves the continuous scale. The 4295 term represents the existing integer epsilon. A different b can be chosen for each head, with no cross-head conversion before the gain. Rounding W itself still changes the scores.

For an initial public-energy control fix J=4294639621. Use A=round(Ja/(128√D)), C=round(Jc/(128√D)) and round (AZ₁+CZ₂)/J once. The registration and verifier can compute the two coefficients using integer square roots with a fixed sign convention. The pre-round perturbation is at most √(2S)/(2J). The [stride encoding](I0470-guarded-norm.md) uses two 16-bit remainders, one virtual. The output can be recovered from its [weak opening](I0472-packed-division.md) if the independent numerator and source bounds hold. The head energy and the linear rotary read have to be reduced together to the original Y and W. Neither the dense verifier coefficient pass nor the energy sumcheck is free.

## Preventing wrap before using S

Use ordinary real norms for the cap and integer products for the implementation. Write

    r(A) = maxᵢ Σⱼ |(AAᵀ)ᵢⱼ|.

The symmetric Gram form is bounded by r(A) times squared Euclidean length by 2|xᵢxⱼ|≤xᵢ²+xⱼ². Apply Cauchy to the input and the adjoint of its output. F3250–F3251 give ‖Ax‖²≤r(A)‖x‖². The separate Frobenius alternative follows from Cauchy on each row. Using r(W) with the true ‖Y‖² requires authenticating that scalar first.

Write Y=diag(g)t−e with t=64X/√(4ΣX²+4295) and g the registered hidden gains. Then ‖t‖≤32. For the nonadjacent rule with mass at most five the per-coordinate absolute error is less than two, hence ‖e‖≤64. Apply F3252 to obtain

    S ≤ (32 ceil√r(W diag(g)) + 64 ceil√r(W))².

This bound uses only model data. If below P=2⁶⁴−59 the canonical field claim for S determines the true integer by F3253. The radicand D itself can be much larger than P. Compute D outside the field or select a certified interval directly in S. Using a field inequality on D without a further lift would be insufficient.

See [Lean](../Akita/RawHead.lean), the [axiom audit](../../bench/akita-opening-chain/results/raw-head/axioms.log) and the [registration screen](../observations/O0189-raw-head.md). The proof covers the conditional operator bounds and lift. It assumes the normalized inputs, registered matrix and field claim. No PCS layout, opening proof, end-to-end accuracy or time follows from these bounds.

## Candidates after screening

All heads have at least one safe scale among 1024, 2048 and 4096. Retain the finest certified scale up to 4096 per head as one control. A second option splits only a failing head's sum of squares into blocks before lifting each scalar. The largest barrier on long requests is the public energy stream. At 1024 positions and 672 heads even one eight-byte scalar per head and position is 5,505,024 bytes. [Committed labels](I0165-norm-rows.md) and [square intervals](I0419-root-grid.md) can replace these scalars if the coefficients have a sufficiently short description. E03369–E03371 suggest using the carrier orbits for that purpose.
