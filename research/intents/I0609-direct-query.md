---
id: I0609
from: [I0001, I0392, I0393, I0394, I0399, I0446, I0483, I0514, I0521, I0554, I0555, I0556, I0557, I0601, I0608, F1749, F2684, F3742, F3747, F4016, O0132, O0257, O0259, O0306, E03902, E04293, E04296, E04298]
keywords: [Qwen3.5-0.8B, Qwen4-35B-A3B, Gated DeltaNet, virtual query, post-write read, gated RMSNorm, innovation, clock]
---

# Can the post-write query go straight into a direction certificate?

The [0.8B reference](https://github.com/huggingface/transformers/blob/6829bfa6a398c5c0cfab26a4f652586c2a2641c2/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L475-L536) and [Qwen4 reference](https://github.com/huggingface/transformers/blob/6829bfa6a398c5c0cfab26a4f652586c2a2641c2/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L380-L438) both read the updated state with a query scaled by 1/√128. In the sequential decoder this read is normalized inside each value head, weighted, multiplied by SiLU of a separate projection and passed to an output projection. The next state uses the innovation. A final state, if requested, has to be handled separately.

## Compare two integer functions on identical drives

Use the [prime clock](I0554-prime-clock.md) and [raised digits](I0557-raised-clock.md) for the feedback. Keep the drive, clock and initial condition identical. A provisional scale for V is 1024, with absolute code cap 4096 and gain 1 ≤ g ≤ 16. Use the [live moment](I0555-live-moment.md) hypotheses at up to 4096 positions, L = 128, M = 65536s, 257 ≤ s ≤ 511. The virtual query l = QᵀP⁺ then represents the output before gated normalization in units 1/(1024gM√128). The old query division gave Y = RN(l/q). Normalize l directly and ask how much the two results can differ.

For epsilon 10⁻⁶ the integer stabilizer is E = RN((128·1024gM/1000)²). Take k = 2048 and [squared radius](I0608-squared-radius.md) 128k². Establish divisors, moment bounds and signed normalization including zero queries. Verify that all coordinates share exactly the same causal state, and compare the representation against the early joint high words of the old recurrence.

This is a proposed fixed-point decoder. A proof for a head at fixed drives cannot establish model accuracy. A different output affects later layers and thereby future drives in those layers. Transfer to Qwen4 should preserve its distinct gates and clocks even when Q and K repeat.
