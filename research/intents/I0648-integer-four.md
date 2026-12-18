---
id: I0648
from: [I0001, I0432, I0435, I0523, I0561, I0608, I0619, I0644, I0645, I0646, I0647, O0263, O0313, O0326, O0337, O0349, O0350, E04632]
keywords: [Qwen3-4B-Instruct-2507, integer attention, grouped query, rotary embedding, half-up rounding, common mass, full decoder, Q40]
---

# What survives a fully integer attention path on 4B?

Apply the [g26 attention rule](../observations/O0263-mass-isolation.md) to the [single-pair decoder](../observations/O0350-ffn-transfer.md). Use the 4B configuration for all shapes and frequencies. In particular the rotary base is 5000000 and each KV head is used by four consecutive query heads. Start with Q12 embeddings shifted to Q40. Use the exact k=1024 direction before attention. Fold the first norm gain into Q, K and V at Q16 with a power-of-two shift per input column as in [the converter](../../qwen3-proof/prepare.py). Round the projections to Q10 with positive half ties.

Keep the shaped divisor of [the integer arithmetic](../../qwen3-proof/src/arithmetic.rs), balanced gains multiplied by 416 and Q8 trigonometric codes. At each query find the first integer shift at which the sum of rounded masses over the causal prefix is at most 4096. Use the residual at the current position. The resulting V sum times Q12 O is Q34 and shifts six bits to enter the prefix. Use the original Q40 FFN, then finish with the same Q12 tied comparison and Q10 logits.

Separate static integer bounds from trajectory checks on the 8 fixed histories. Count all shifted gaps beyond the old alphabet, signed excursions, rotation and band widths. Retain every token even when the former proof profile would fail. Test the [signed representation](I0646-shifted-row.md) and the [new low interval](I0647-wide-low.md) on the actual divisors. Compare the resulting policy to both the floating reference and the shared-FFN control. Look for errors common to both, and check how much work moves into lookup support, commitments and response verification.
