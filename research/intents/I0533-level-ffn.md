---
id: I0533
from: [I0001, I0272, I0412, I0432, I0443, I0453, I0455, I0488, I0490, I0523, I0529, I0532, F3020, F3021, F3022, F3023, F3523, F3574, F3577, F3578, F3580, O0173, O0175, O0202, O0235, E03728, E03729, E03730, E03732, E03736, E03737, E03738, E03739, E03740]
keywords: [virtual FFN, total level, raw Gate, signed digits, SiLU, cumulative labels, time projection, activation precision, accumulator]
---

# Can the virtual FFN retain fine weight and activation grids on a short prefix?

The [earlier virtual procedure](I0443-virtual-swiglu.md) gained by keeping all hidden coordinates out of the commitments. Its single output grid makes the next [residual](I0523-folded-prefix.md) wide. Apply [the coefficient rule](I0532-level-product.md) to that same projected architecture with a single raw Gate address. The label remains nonlinear on every channel, including those where a [cubic replacement](I0490-integer-cubic.md) was inaccurate.

## Arithmetic and integer lift

Let H have scale 2ʰ, Up and Down have base exponents u and d and digit polynomials U and D of degree L in radix r=2ˢ. U here includes the raw projection on H. Keep the Gate at a separate scale 2ᵍ. Choose a single rounded SiLU column Eᵢ per activation scale 2ᶠ rⁱ, all on the same signed raw address. Start from the folded BF16 Up and the BF16 Down. Round to their finest scales before splitting. Compute

    Nₜₖ = Σⱼ [zᴸ] Uₜⱼ(z) Dⱼₖ(z) E(z,Gₜⱼ).

The scale per Q10 output unit is 2^(h+u+d+f+sL−10). With L=2 there are three Up projections and three Down projections. At Down digit k take the sum of Uⱼ E_{L−j−k} over j≤L−k at each hidden site before that projection. Use integer multiplications wide enough for all partial sums, including the activation tails.

Bound each signed Uⱼ by the [registered column test](../Akita/VirtualSwiGLU.lean) F3020. If a Gate address has bound M and q=2^(g−f−si)>0 is an integer, a label of magnitude at most floor((M+floor(q/2))/q) suffices. This holds for signed nearest SiLU with zero and identity tails when the tabulated values satisfy the cap. Sum products of these bounds with absolute Down digits over the same triangle. Use [the prefix lift](I0523-folded-prefix.md) only after checking this envelope and all its premises. A large base Up digit may require its own encoding. Do not sign-truncate the weights to the intended contract.

For a real activation C and real contributions xⱼ,yₖ of the two digit projections, each retained term has error at most |xⱼyₖ| times the activation error at the remaining level. For ordinary nearest rounding the latter is at most 1/(2·2ᶠ r^(L−j−k)) in real units. Each omitted pair contributes |xⱼyₖC| at most. This controls the change from the two finest quantized matrices using C on the same input. Account separately for all matrix rounding, the activation definition, H, Gate and subsequent accumulation.

## Form the message once

Let aₜ be a time weight after the prefix projection and Bⱼ the Down polynomial projected over the output coordinates. Include the suffix factor in a or B. The full guarded message, including coefficients above the desired level, is

    zᴸ (Σₜⱼ Eₜⱼ + z Σⱼ Bⱼ Σₜ aₜ (Uₜⱼ Eₜⱼ)).

Multiply U and E at each Boolean position before the projection, including all their terms in this step. Only 2L+1 coefficients need separate time contractions. Use the integer operands as long as possible before the first field multiplication. A product of separately extended time values does not implement this sum. At the final column point evaluate the mixed Up and Down digits, then use the [ordinary endpoint identities](I0443-virtual-swiglu.md). F3581–F3585 cover the [projection and bounds](../Akita/LevelFFN.lean). See the [axiom report](../../bench/akita-opening-chain/results/level-ffn/axioms.log).

An alternative truncates U B before the lookup, using Uⱼ times Σ_{k≤L−j} z^(j+k)Bₖ as the final weight contributions. This shortens the column message and removes the final occurrence multiplication by B. The full time-first product above includes terms that truncation excludes, and may cease to work without additional cross totals. Measure both before choosing. Include the larger model commitments, the table keyed by G, every proof of a terminal and the cost of producing all matrix products. The finest model digits are registered inputs, separate from the early trace.

At E=24 the [single refinement](../observations/O0248-level-history.md) matched the observed scale of loss of the two-refinement grid and had lower KL than the plain grid on all 64 histories. Retain the smaller construction in the capability and proof comparison.
