---
id: I0558
from: [I0001, I0147, I0432, I0443, I0500, I0521, I0522, I0523, I0525, I0532, I0533, I0543, I0546, I0550, I0552, I0553, F3039, F3323, F3504, F3505, F3676, F3677, F3678, F3679, F3721, F3724, F3725, F3728, F3731, F3733, O0248, O0252, O0255, O0258, E03920, E03922, E03925, E03926]
keywords: [Qwen3-0.6B, affine correction, odd radix, exact prefix, prime ladder, signed byte, vector bound, propagated histories, Akita]
---

# Can a short refined direction carry a complete sequence of residual updates?

The [one-refinement reference](../observations/O0258-short-prefix.md) uses E=24. The [local FFN](../observations/O0252-direction-grid.md) was accurate even at E=22 with a refined input. The [factor test](I0552-factor-direction.md) could recover a coarse direction on new prime grids and the [coordinate argument](I0553-coordinate-radius.md) suggests how to store it in a byte. These results used different trajectories. Test them together on the same complete histories.

## One candidate

The prefix X has 2²² units per Q10 unit. Accumulate every update in these units without any residual rounding. For the discrete direction use 4X and stabilizer energy 4295·2⁴⁶. At the first call only, multiply these inputs by 16 and 16² respectively. Set R=32b with b=256 or 243. Choose the [score](I0521-discrete-radius.md) crossing on the prime-only version of the [frozen ladder](../observations/O0255-factor-direction.md). Use H=RN(4X/d) with the indicated entry convention. Use radius R on all 57 stages. Fold 256/b into input and final gains. Keep Q26 QKV inputs to Q10 rounding, rounded V, diagonal-corrected nonnegative attention mass 1024 and Q12 O. Use an unrounded Q18 Gate. Compare the same predictions of the complete vocabulary.

At r=61 split H=rA+J, A=RN(H/r). Form each integer base matrix and its refinement by first rounding the real weight at 256r and splitting the result by r in the same way. Call their Up projections on H and A respectively Uᵢ and Tᵢ. Let g,f,e be the nearest labels of the same Gate at 256r, 256 and 256/r. At positive tail use the same linear labels and at negative tail use zero. Define

    P₀ = U₀ f + U₁ e + T₀(g−rf) + T₁(f−re)
    P₁ = U₀ e + T₀(f−re) + T₁ e
    update = D₀ P₀ + D₁ P₁.

In the coefficient description of [I0546](I0546-direction-grid.md) the activation polynomial has coefficients e,f,g in ascending order. This implements the degree-two coefficient of the product of four polynomials. The trim control drops T₁e, and the base control drops all three corrections and T₁e. The binary control uses r=64. At odd r the rounded label cascade is uniquely determined by the finest level. A verifier with the public integer dictionary can derive both lower labels. This does not eliminate proof obligations for the Gate address or the guarded lookup.

## Inference and integer lift must meet

Given a sound prefix and genuine update at a step, check the [weak lift](I0552-factor-direction.md) first using the previous Euclidean bound plus the maximum update entry. Reconstruct both H and A. Use the previous Euclidean bound plus the Euclidean norm of the vector of update caps to limit ‖4X‖. Where this bound is at most (2³²−17)d the true H energy can be read from a single base-field element. This work precedes the score. After the score passes, shrink the prefix to d(R+1) in the same units and the code to R+17. At the first boundary divide the input radius by 16 with outward rounding. Use a public bias of −7 or 8 at b=256 and none at 243 for the 61 split. Charge all public information.

Apply the matrix norms and the half-radix correction bound to P₀,P₁. With nonnegative mass of fixed sum, value channels feed the O envelope without a sequence length factor. Count separately the integer lift, correction windows, largest addresses, weak products, shift-dependent types, registration and extra projected terms. An observed sufficient bound on this panel is not coverage for all requests. The measured byte contract is a conditional planning input. In particular the small factor 61 requires its own unit argument on the extracted multiplier.

No generation cutoff is used in this comparison. Each inference variant must be compared against the original checkpoint, and any apparent gain over once24 still needs a matched proof and a capability test.

[F3764–F3769](../Akita/GridPrefix.lean) and the [axiom audit](../../bench/akita-opening-chain/results/grid-prefix/axioms.log) connect the odd label corrections to coarse rounding, the two integer Down inputs to the coefficient projection, and a bounded update and previous prefix to the next normalization energy. The latter uses the genuine nearest output, which has to be recovered independently before applying the score.

[O0260](../observations/O0260-grid-prefix.md) covers all five full trajectories. The smaller radius removes every observed signed byte adjustment. All four odd-radix screens passed the conditional budgets, but all five arms lost conditional fit against once24. Check the common mass change independently before assigning this loss to the grid.

The [mass isolation](../observations/O0263-mass-isolation.md) improves all four tested odd grids without widening the prefix supplied to the direction. Prefer p=12 for the next matched comparison.
