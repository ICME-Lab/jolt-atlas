---
id: O0049
from: [I0094, I0115, I0123, I0127, I0130, I0139, I0155, I0178, I0182, F0538, F0541, F0611, O0042]
keywords: [Qwen3-0.6B, gate planes, MLP, panel packing, terminal claims, proof size, extension field]
---

# One gate message accounts for most of the model reduction

On the fixed 1,001-prediction prefix, the [logged application](../../bench/akita-opening-chain/results/qwen3-fold/prefix-events.csv) contains a single message at stage 3, round 2 of 14,364 base elements, or 7,182 quadratic elements. It is 114,912 of 123,104 bytes. [I0130](../intents/I0130-suffix.md) studies the six coordinates following this message.

The [later measured model reduction](../../bench/akita-opening-chain/results/wideall/compare.csv) is 124,960 bytes. The [gate retirement](../../bench/akita-opening-chain/research/qwen-fold/mlp.rs) still transfers 21 lanes per block, three blocks per tile, three tiles per panel and 38 panels. Hence this step still takes 114,912 bytes, about 92% of this file. The additional 116 extension values come from the input claim, two scalar initial projections, 57 residual reads and 56 attention reads in the linked case. The [representative cover](../intents/I0133-certified-head.md) has a different opening and public inputs.

A dense panel uses 63 of the 64 remaining addresses of each signed tile. The arithmetic paths use shifted digits while the final physical opening uses signed digits. This count describes the present reduction and the archived reference. It gives no lower bound on the bytes required for an Akita opening.
