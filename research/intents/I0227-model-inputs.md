---
id: I0227
from: [I0226, I0119, I0103, I0026, I0027, I0223, F0175, F0434, F0634, F0636, F1217, F1532, E01911]
keywords: [routed MoE, shared inputs, weight projection, sumcheck, tag separation, independent verification, layer axis]
---

# Can the same model projection serve arbitrary local routes after merging repeated inputs?

The [shared Qwen coefficients](I0119-weight-basis.md) saved time in a small part of proving. With the large shape and 24 local clients, their potential value shifts to memory. Use [the exact integer operands](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#7-feed-forward). Combine destinations receiving the same input. In each bank, enumerate u = (layer, optional expert, input column). Express the result as

    Y(u) = Σₘ θₘ Σⱼ aⱼ Wₘ(j,u)
    Vₛ(u) = λ(layer(u)) Σₜ bₜ Xₛ(t,u)
    claimₛ = Σᵤ Y(u) Vₛ(u).

Use one common weight projection across slots. The unprojected local inputs include the selection mask, its scale and its original rounding. A different slot may choose an entirely different expert. Assign the destination tags θ and equality coordinates a to output pieces and use separate layer coordinates to generate λ. Use distinct tags for different products, with the same tag for every contribution to the same output, including both halves of the one down sum. This is the [tagged check](../Akita/Tagged.lean) on tables indexed by layer, time and row. One tag per operation is insufficient if the layer coordinates are omitted.

| Inputs sharing one local projection | Number of columns before final packing |
|---|---|
| Q, K, V from the same attention normalization | L d |
| Attention output | L d |
| Dense gate and up, or shared gate and up with the router | L d |
| Dense and shared down | L(f + fe)/2 |
| Routed gate and up | L NE d/2 |
| Routed down | L NE fe/2 |
| Output vocabulary | d |

Keep dense and shared types in separate banks. Per bank the same map from u to the layer and input holds for every member. When a matrix has several row pieces, give each piece the same column order. A member's height may differ. Tags θ are independent of u, so every terminal Y(r) is computable from the members' individual Wₘ(a,r) openings. A tag that depends on u cannot in general be moved through this contraction. Keep the member values needed by Akita even after Y has lost their distinctions.

Pad only the last shard of a bank, or split its column count into powers of two. Subtract completed terms from each local claim when their last column has been folded. All live terms still have quadratic rounds. The challenge comes after fixing every slot's message, and the proof of each slot must reproduce that order. Binding the membership of the slot, checking integer ranges and routing, recovering the actual model from the PCS and bounding Fiat–Shamir trials are distinct requirements.

## Scope of the algebraic result

[ScaleScreen](../Akita/ScaleScreen.lean) proves the sum identities and the interactive loss bound, including adaptive joint messages and retirement with authentic endpoints. [F1559](../Akita/ScaleScreen.lean) gives (d+1+2k)/q for a fixed false slot when each tagged residual has arity at most d and there are k common quadratic rounds. For 10 time bits, at most 6 layer bits, 14 row bits per piece and at most 24 column bits this is at most 79/q for the projected products alone. One may charge a union over slots if the target is chosen afterwards. This excludes all later checks, the noninteractive conversion and the PCS.

[Sable](https://arxiv.org/pdf/2611.14083#page=14) and [zk-Sable](https://arxiv.org/pdf/2612.01392#page=2) provide related use of shared projections and local statements. Here the selection mask is part of each slot's exact integer input, and Akita needs separate authenticated terminal values. There is no client or weight privacy claim.
