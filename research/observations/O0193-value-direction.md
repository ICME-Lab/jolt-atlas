---
id: O0193
from: [I0435, I0471, I0478, I0479, F3273, F3274, F3275, F3276, F3277, O0192, E03401, E03404, E03405, E03408]
keywords: [Qwen3-0.6B, value projection, output direction, signed residual, common mass, quantization, cancellation, lift margin]
---

# Contracting V with each output direction certifies a high-word change of at most 98

Use all 28 layers of the original BF16 Qwen3-0.6B checkpoint with [these layer radii](../intents/I0478-gram-cap.md). For each of 1024 outputs and 16 heads separately, apply [I0479](../intents/I0479-value-direction.md) to its output matrix segment and the matching V group. The cost is a registration pass. The caps assume ‖t‖≤u, ‖e‖≤64 and nonnegative weights of one fixed total.

For [rounded V](../../bench/akita-opening-chain/results/value-direction/rounded.csv) at mass 2²⁰ and output denominator 4294639621, the update cap is at most 6,407,435 for m=16, 6,406,787 for m=8 and 6,406,882 for m=4. At m=16 the layer-26 accumulator bound falls from 42,110,288,590,274,560 to 27,517,623,348,494,336. Every ratio to the former bound is below 0.705.

For [unrounded Q12 V and O](../../bench/akita-opening-chain/results/value-direction/direct.csv) the numerator and denominator both scale with the total mass. The largest update bound is 6,406,176. At total 2¹⁷ the minimum signed lift margin is 4,269,378,003,873,562,565. At exponents 18, 19 and 20, respectively 26, 20 and 12 layers pass. A failed sufficient bound does not imply an actual overflow. The high difference is at most 98 in every passing configuration.

[Reproduction](../../bench/akita-opening-chain/research/value-direction/README.md) checks the fixed integer products and square roots. The conclusions apply to the final mathematical sum, conditional on the registered weights and input hypotheses. They do not establish the high range of an arbitrary sum of updates, partial machine bounds, an inference quality score or a prover speed.
