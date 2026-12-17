---
id: I0629
from: [I0001, I0406, I0432, I0614, I0615, I0627, I0628, O0138, O0149, O0321, O0335, O0336, E04488, E04489]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, shared embedding, vocabulary cost, teacher forcing, input rounding, output rounding, tied weight, centered quotient]
---

# Which tied integer grid is worth proving on actual text?

Earlier [quality controls](../observations/O0138-grid-operators.md) varied the vocabulary and residual grid. The [short quotient](../observations/O0335-short-quotient.md) leaves each exact ranking intact, but its byte advantage depends strongly on the score grid. A tied table perturbs its own inputs. Evaluate the quality and sufficient-comparison costs together on the same tokens.

## Distinguish the two uses

For the [eight histories](../observations/O0336-decoder-intervention.md) use each checkpoint's own tokenizer on the same source text and use the same start indices on each token stream. Compare each model to its own continuous computation. Use the stored weights in float32. For each b in {10,11,12} take W = floor(2ᵇ W_BF16 + 1/2) and look up the input embedding at scale 2⁻ᵇ. Keep all transformer blocks continuous. Cross the original and rounded inputs with the original and rounded output. Include a separate control for normalizing into Q10.

For last hidden x and gain γ, use the model's epsilon and offset convention. Let H be the nearest integer to 1024 x / √(mean(x²)+ε), and G the nearest integer to 1024 γ. Use ties toward positive infinity. The rounded output has score integer floor(W·(G H)/2^(b+10) + 1/2) at scale 2⁻¹⁰. Compare all next-token probabilities, winning IDs and recorded targets. Inspect shared shifts in logit space, large individual errors and uncertainty across windows. The two input paths test the effects of the same weights as they reach the output at different depths. No quality tolerance is assumed.

## Preserve the comparison

For the matched tied grid, feed Y=G H to both auxiliary tests. Use identical leader sets in the original and centered comparison. Count all exceptions with the lower ceiling, both for the single winner and the ordered first twenty. Retain a score-independent sample or evaluate the entire panel. Report costs per prediction, their tails and the effect of sharing a registration across many prompts. The scoring study assumes an honest latent H. Quantized transformer layers, its authenticated derivation and device pricing are separate questions. Keep every recorded history and label even when it would fail a generation policy.
