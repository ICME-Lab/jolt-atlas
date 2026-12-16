---
id: O0196
from: [I0417, I0423, I0424, I0467, I0475, I0482, F3290, F3291, F3292, F3293, F3294, F3295, F3296, O0159, O0160, O0185, O0188, E03431, E03433, E03434, E03435, E03437]
keywords: [Gated DeltaNet, prime innovation, coordinate keys, weak gate, clock speed, quantization, synthetic stress, signed high corrections]
---

# The prime read saves tests but can increase the population of high codes

For [the constant divisor](../intents/I0482-prime-innovation.md), [trial division](../../bench/akita-opening-chain/results/prime-innovation/search.csv) and exhaustive common-alphabet search above 2³¹ first succeed at offset 245 under the stated stride rule. The remaining weak-lift margin at the conservative bounds is 8,716,719,077,121,586,010. This is a numerical screen, conditional on the selected carrier and recomposition bounds.

Use four increments from the [bias-only panel](O0159-retention-energy.md) at W=9 with 4096 steps. Select the slowest, upper median, closest to one and fastest. Use identical phases, clipping to [257,511] and carrying at the midpoint to 514. Each of 128 value channels receives synthetic integers. The query and the key of a step are the same coordinate vector of length 128 with one entry 128. Both versions compare to unrounded feedback at the original gate on the same clock including expiration. Include every innovation and post-write query after restoring common units.

For independent uniform integer drives in [−4096,4096], pool the half gate and uniform integer gate on [0,256]. The [full records](../../bench/akita-opening-chain/results/prime-innovation/integer.csv) give

| g | Old RMS | Prime RMS | Old high fraction | Prime high fraction | Peak prime code |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.296032 | 0.293663 | 0 | 0 | 13285 |
| 4 | 0.065773 | 0.073499 | 0 | 0.0004628 | 53140 |
| 16 | 0.016221 | 0.018458 | 0.306059 | 0.389593 | 212559 |

At a repeated key and g=16, the constant unit drive with integer gate 1 has RMS 0.017805 old and 0.009923 prime. Alternating ±4096 with gate 256 gives 0.012698 and 0.007754. Its peak prime code was 257792. None of these controls samples the logits or the actual K, Q, V or write gates of either model. See [the script and conditions](../../bench/akita-opening-chain/research/prime-innovation/README.md). Measure high-word representation, downstream consumption and quality before selecting g.
