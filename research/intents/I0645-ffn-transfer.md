---
id: I0645
from: [I0001, I0406, I0432, I0629, I0644, O0313, O0315, O0336, O0337, O0349, E04623]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, decoder intervention, Q40, direction coverage, teacher forcing, perplexity]
---

# Does the single pair survive depth and the full vocabulary?

Test the [Q40 candidate](I0644-fine-prefix.md) against the Q34 two-face rule with the same inputs as [the tied study](../observations/O0337-tied-quality.md). For each arm run the attention or recurrent sublayer on its own preceding state, with the original weights promoted to FP32. Give the resulting increment 34 fractional bits. Add it exactly by shifting to the prefix scale. Use the registered ladder with E=n·4295·2^(2p−32), A=n·k² for prefix scale p. Feed k=256 to the FFN. Check k=1024 after each FFN and use that direction for the terminal vocabulary projection. These intermediate k=1024 checks diagnose coverage. They do not replace the FP32 normalization inside attention.

Use half-up rounding throughout. With G,U,D as in [O0349](../observations/O0349-fine-prefix.md), write U=8u+a and D=8d+b using the nearest coarse coefficients. With direction h and labels f₈,f₅ at Gh, compare

    Q34    d((uh) ⊙ f₈ + (ah) ⊙ f₅) + b((uh) ⊙ f₅)
    Q40    D((Uh) ⊙ f₈).

Initialize from Q12 tied embeddings and project the Q10 final direction with the Q10 gain and Q12 tied weights, rounding the final logits to Q10. Compare entire next-token distributions to the reference. Count top changes, losses, gains and changes away from close margins. Report the isolated tied control as well. Keep all next positions and the original histories, even if the new decoder would have preferred other tokens.

What do the denominator, carry, predecessor and exterior lists actually cost at larger widths? Check whether a failure is intrinsic to the arithmetic or confined to a representation. Keep measured errors separate from any claim about proof speed or unsampled prompts. If the arms are close, localize the errors shared between them before using more model capacity for another projection.
