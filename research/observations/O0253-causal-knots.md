---
id: O0253
from: [I0001, I0432, I0443, I0453, I0459, I0488, I0547, F3680, F3681, F3682, F3683, F3684, F3685, F3686, O0170, O0181, O0201, E03835, E03836, E03837, E03841, E03861, E03865]
keywords: [Qwen3-0.6B, SiLU, causal anchor, public suffix, grouped lookup, repeated tokens, tangent, derivative, local error, calibration]
---

# Token repeats were common but the first occurrence gave a poor Gate predictor

On the [same exploratory split](O0201-cubic-read.md) of the [64 v16 histories](O0170-swiglu-quality.md), use the first position with the same visible token suffix in that request. Keep its original activation label and vary the slope applied to the raw Gate difference. Preserve all supplied input positions, the original Up at each position and the original Down contraction. Fit on the first 32 histories by input digest. Hold the other 32 for this comparison. Earlier research has used both sets.

The [counts](../../bench/akita-opening-chain/results/causal-knots/counts.csv) include 15756 repeated positions at length one among all 22956 inputs and 9295 at length two. With separate powers of two per request the original 32256 time slots become 9600, 19328, 25344, 27648, 30464 and 31232 at lengths 1,2,3,4,6 and 8. These are candidate key slots. They exclude the [group reductions](../intents/I0547-causal-knots.md), correction products, projection and opening work.

## Displacement on 11514 held positions

Use layers 0, 4, 8, 12, 16, 20, 22 and 27 independently. Select 1024 of 3072 channels in each layer separately by fit error times squared Down norm for each arm. Keep the others exact. Reuse is the fraction of hidden positions that could avoid their own label. Report percentages for the norm of all unrounded Down differences divided by the norm of all held rounded outputs in the same units. Hold keeps the original label at the anchor. Shrink moves the tangent toward one half with a fitted coefficient per channel. Hindsight uses a separate slope fitted on the very group being evaluated, including future positions. It is inadmissible for causal inference.

| Suffix | Duplicates | Reuse | Hold | Tangent | Shrink | Hindsight |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7851 | 22.729 | 5.510 | 6.409 | 5.936 | 1.223 |
| 2 | 4560 | 13.201 | 3.126 | 3.129 | 3.004 | 0.497 |
| 3 | 2863 | 8.288 | 2.311 | 2.016 | 1.945 | 0.289 |
| 4 | 1859 | 5.382 | 1.823 | 1.442 | 1.390 | 0.190 |
| 6 | 857 | 2.481 | 1.297 | 0.916 | 0.893 | 0.108 |
| 8 | 427 | 1.236 | 0.883 | 0.666 | 0.646 | 0.061 |

At length one on all channels, reuse would reach 68.187%, with 63.166% displacement for Hold and 144.279% for Tangent. Even Shrink had 124.702%. Using the quadratic constrained to pass through zero was unstable near zero with the rounded anchor labels. Its selected-channel displacement exceeded 295% at every length. The [complete table](../../bench/akita-opening-chain/results/causal-knots/summary.csv) includes the secant, fixed half, two quadratics and all-channel results. See [per-layer statistics](../../bench/akita-opening-chain/results/causal-knots/layers.csv) and [reproduction](../../bench/akita-opening-chain/research/causal-knots/README.md).

For a single duplicate a nonzero Gate difference can let a hindsight slope fit that value exactly. Its optimum is defined before interference through Down. It cannot bound all admissible methods after Down. The [calibrated cubic](O0201-cubic-read.md) gave 3.085% with one third of channels on this split using more features and different computation. The public groups do not look competitive here without a better causal predictor. These frozen comparisons give no task-quality threshold, propagated loss or proof timing.
