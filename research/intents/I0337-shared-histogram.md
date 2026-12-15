---
id: I0337
from: [I0001, I0017, I0128, I0223, I0230, I0254, I0266, I0285, I0286, I0327, I0328, I0335, I0336, F1964, F1967, F2319, E02582, E02583]
keywords: [shared histogram, independent verification, disjoint slots, global guard, affine lookup, public transcript, Akita]
---

# Can independent recipients share the entire late table?

In [the low-residue method](I0335-split-gaps.md) the large cost for short inputs is frequently the late alphabet. Consider S slots of N live pairs, one common dictionary of H keys and the same list of lookup functions. Each slot may have different weights, messages and a different recipient. The goal is for a third party to check one specified statement without the other recipients' packets. A common proof and a small public list of scalars are allowed. Distinguish independent verification from hiding all other information.

## Bind the complete interface

Each recipient must identify its slot in a binding context. Authenticate all early sources and any factors needed to determine every key and weight. Fix the shape, masks, field, table functions and all cross totals. Bind the specified slot's data to the actual claims of that request. For the other slots the verifier only needs them to define fixed algebraic inputs to the global test. A false input for an unrelated request need not imply anything about the truth of the recipient's statement. A shared proof can nevertheless fail as a whole.

Use the union of slots and live cells as a single occurrence set. Extend the direction for slot s and column j by zero outside that slot. Use an independent coefficient rₛⱼ on each such direction, including every local output weight. Take one common unit direction with coefficient r₀ and no intercept. Then

    Wₛᵢ = r₀ + Σⱼ rₛⱼ wₛⱼᵢ
    Cₓ = Σ_{s,i with kₛᵢ=x} Wₛᵢ
    Σₓ Cₓ fₗ(x) = r₀ Gₗ + Σₛ Σⱼ rₛⱼ Tₗₛⱼ.

Gₗ is the unweighted total on the whole union. All its values and all T must precede r. Include even the otherwise unused cross totals. For example with an output direction, a displaced mask and a row-product endpoint per slot, and two functions, send 2(1+3S) field scalars including the prescribed ones. For S=24 at 16 bytes per scalar this is 2,336 bytes, before framing and openings. Remove the mask direction only if it is identically absent.

## Check all slots with one histogram

Commit the H elements C with Akita after r and before two independent fresh poles. Every recipient checks the same projected totals and the same global fraction argument. [F2365–F2368](../Akita/SharedHistogram.lean) give error at most 1/q+(SN+H−1)²/q² for an incorrect selected-slot total or invalid key, under the [affine argument](I0286-affine-lookup.md) and SN below the characteristic. F2370 checks two numerical substitutions. This is a fixed-prefix result for exact scalar checks. It does not charge the reductions, authentication of the factors, queries to the transcript, retries or PCS errors.

Never accept an unverified correction from the other slots at a pole. [F2369](../Akita/SharedHistogram.lean) exhibits the problem. If the verifier only checks its own fraction and accepts an adjustable remainder, any target can pass. In particular it is insufficient to authenticate a commitment while allowing a free value at a derived-weight endpoint. Reduce the common tree to authenticated global sources. A joint slot axis on a [shared trace](I0254-packed-trace.md) is a candidate. All per-slot maps or public parameters needed at that endpoint must be visible or independently authenticated.

## Reprice the split

The ideal early bit count SN log₂ V grows with slots while the single late term 128 B/V does not. This may favor the fully direct case V=1 even at moderate batch size. Make the same comparison across layers only if they can share the binding and projection boundaries. A layer-by-layer prover that has discarded private early data can incur extra rereads. Keep the cost of the global occurrence argument, row certificates and recipient-specific checks separate.
