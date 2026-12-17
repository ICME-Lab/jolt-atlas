---
id: I0561
from: [I0001, I0435, I0515, I0517, I0523, I0552, I0558, I0559, F2963, F3764, F3768, F3769, O0229, O0248, O0258, O0260, E03645, E03939, E03940]
keywords: [attention mass, signed byte, Qwen3-0.6B, discrete direction, update envelope, exact rescaling, causal prefix, common first token]
---

# Which precision actually costs another witness on the short direction?

The [short grids](../observations/O0260-grid-prefix.md) share a strong change and a higher loss than [once24](../observations/O0258-short-prefix.md). They already multiply the exact prefix by four before taking its direction. Exploit that scale directly.

Represent the prefix in units 2²⁴ per Q10, keeping the prime ladder and initial embedding adjustment. At attention mass 2ᵖ for p in {10,11,12}, add 2^(12−p) times the unrounded Q12 O projection on the weighted V. Add four times the old FFN result. For p=10 this is an exact change of coordinates. At all three masses the registered bounds for both updates are identical in these units. The attention table, shift, intermediate weight bounds, actual changes in d, window and support must still be counted.

Isolate one initial token across the five original arms. Compare all supplied continuations on increased masses and on the less expensive coefficient controls. Measure changes relative to the corresponding p=10 arms and to the common reference. Preserve the stop and every target. These controls do not replace task evaluation or an Akita proof.
