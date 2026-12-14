---
id: I0170
from: [I0001, I0108, I0130, I0146, I0147, I0148, I0151, I0161, I0162, I0165, I0168, I0169, F0314, F0317, F0534, F0536, F0672, F0674, F0676, F0842, F0843, F0844, F0845, F0846, F0847, F0848, F0852, F0853, F0854, F0912, F0913, O0029, O0031, O0033]
keywords: [residual energy, RMSNorm, reciprocal scale, radix 255, Freivalds, mixed terminal, state opening, Akita, copy constraint]
---

# Can two Akita groups certify every residual normalization without sending energies?

[O0033](../observations/O0033-channel-slots.md) leaves 57·8T bytes of public residual energies in a proof at padded height T. This is the same cost for one prediction or a thousand at the same T. Eliminate both that stream and the verifier's 57T integer square roots and divisions. Keep the full 1,024-coordinate Q10 rule and the authenticated final output.

## Known tools

[FlashProve §11.2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L544-L568) commits digits for hidden norms, including square root and reciprocal slacks. [I0165](I0165-norm-rows.md) uses eight short limbs and four virtual distances per head, with an energy term checked in the QA reduction. [I0147](I0147-residual-product.md) already has a sum of squares in its state sumcheck. [Akita's grouped opening](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/advanced-relation-layouts.md#L78-L104) retains distinct local claims and shares the opening relation. [I0168](I0168-channel-slots.md) thus has a second point whose query depends on the result of the state sumcheck.

The [one-sided Freivalds check](https://www.cslib.io/cslib-frontier/CslibFrontier/Algorithms/Lean/Freivalds.html) tests a matrix against an independent vector. Here two independent unrestricted vectors let the two readers charge one scalar for equality of two representations. Check both orders and the effect of adding an existing fixed discrepancy. Keep the [field challenge argument](../Akita/AffineBatch.lean) separate from Akita's short ring challenges.

## Use the unoccupied rows

At each time put the 57 residual certificates in columns 672 through 728 of the 1,024-column Q/K table. Reuse the existing trees, histogram size, eight committed planes and degree-three row reduction. The same row equations apply to 4S + 4295 for residual energy S ≤ 2⁵⁶ and to 32S + 4295 for Q/K energy S ≤ 2⁵³. Check the integer lifts even for noncanonical overlapping limbs. The difference between the two multipliers matters for S not divisible by eight.

Let a and b be the weights of the first two virtual distances. If the low-distance equation receives coefficient v in the state sumcheck, add

    4v (a−b) · col[672+j] · time[t] · x[j,t,k]²

for each step j, time t and residual channel k. The state sumcheck already supports this degree. Drop the former comparison against a public energy. The QA part still accounts for its own factor of 32. The four distances for each row remain subject to their ordinary range checks.

## Avoid a circular read

After the state sumcheck, the scalar still needed from step j is proportional to

    Xⱼ(c,u) · gainⱼ(c) · Σₜ eq(u,t) rangeTimeⱼ[t] qⱼ[t].

The channel point c and time point u were just drawn. The weight also uses the authenticated state X at that point. In general the weighted sum in this expression cannot be computed from qⱼ(u). Reusing just that one value would replace the extension of a product by the product of two extensions.

Use 171 spare time vectors of the high group for a second representation of q. For the honest encoding each scale fits in three radix-255 digits in [0,254]. Subtract 127 from each digit so that the submitted coefficients are in [−127,127]. The decoded field value is a known constant plus a linear functional. The code is used only for this value. Range and rounding are established by the committed norm limbs. No uniqueness or integral lifting of the auxiliary digits is needed. Enforce the new capacity at both ends and exclude these slots from the high-correction histogram.

Sample independent vectors r and s after both commitments. Add the signed copy's contraction to the already transmitted mixed high correction before the state rounds. Add its known offset to the target. Add the corresponding term rⱼsₜ qⱼ[t] to the row integrand. These forces on the two encodings cancel only for the same field matrix, up to the conditional error of the two-sided test. A fixed table error and any existing fixed offset must be set before the draws.

At the end, omit the unknown scale contribution to the ordinary terminal. Its remaining difference is itself a target. Subtract the known digit shift and put the signed target into [the existing late high reduction](../Akita/ChannelSlots.lean), with one time vector per state tree. Bind all the preceding values before drawing the high reduction's coefficients. No new scalar message or catalog entry should be necessary. Confirm this with actual packets, independent verification, fresh inconsistent witnesses, all heights, a capacity failure and the representative output cover. Check that the work has not just been moved to the verifier.

## Result

[F0934–F0948](../Akita/Reciprocals.lean) establish the distance rules, integer bounds, radix combination, late terminal and conditional copy check. [O0036](../observations/O0036-reciprocals.md) gives the results for eight complete Q10 requests. [The replay](../../bench/akita-opening-chain/research/causal/README.md#check-all-residual-scales) includes both fresh inconsistent witnesses and changes to a completed proof. The domain is still limited by the channel capacity and integer bounds. [O0037](../observations/O0037-setup.md) separates two verifier memory questions.
