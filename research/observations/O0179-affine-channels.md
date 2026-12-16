---
id: O0179
from: [I0001, I0406, I0432, I0443, I0453, I0454, F3088, F3089, F3092, F3093, F3094, O0170, O0173, O0175, E03198, E03199, E03200, E03211, E03229, E03231, E03249]
keywords: [Qwen3-0.6B, structured pruning, affine channels, rank reversal, unit substitution, SwiGLU, calibration, conditional KL]
---

# Independent affine fits remove little work before quality deteriorates

On the [64 fixed Qwen3 requests](O0170-swiglu-quality.md), change only the activated products in each of the 28 v16 FFNs. Each layer has 3072 hidden units. Use the [I0453](../intents/I0453-affine-channels.md) two-slope integer predictor, constant label, output mean or zero, taking the best admissible calibration score per unit. Fit on 8192 positions of WikiText-2 validation and rank within each layer by the isolated mean-square error times the squared Down norm. The [procedure](../../bench/akita-opening-chain/research/affine-channels/README.md) fixes the coefficients and mask before reading any of the response prefixes.

## What the calibration predicted

The [layer audit](../../bench/akita-opening-chain/results/affine-channels/fit.csv) passed the static integer envelope for all masks. Divide the sum of local scores by the zeroing score for the entire original network. The scores omit cross correlations and propagation through later layers.

| Replacements per layer | Fitted | Same set zeroed | Independent zero mask | Mask overlap |
|---:|---:|---:|---:|---:|
| 64 | 0.0221% | 0.0759% | — | 32.59% |
| 256 | 0.2137% | 0.4536% | 0.3663% | 49.33% |
| 512 | 0.7013% | 1.3171% | — | 63.40% |
| 1024 | 2.5004% | 4.4591% | 3.2626% | 78.90% |

## What happened to the 17375 fixed targets

Every [request](../../bench/akita-opening-chain/results/affine-channels/items.csv) reproduced the earlier BF16 and v16 top-choice hashes. The [pooled results](../../bench/akita-opening-chain/results/affine-channels/summary.csv) count every target through the end of the supplied response. KL is D(BF16 ∥ candidate) in nats. Strong flips count changes in the 15352 positions where BF16's top-two log probabilities differ by at least one nat. Overflow counts requests exceeding the 17-bit attention gap. Keep even those requests for the diagnostic.

| Replacement | KL | Target NLL | Target is top | Strong flips | Overflows |
|---|---:|---:|---:|---:|---:|
| BF16 | 0 | 0.15504 | 16517 | 0 | — |
| v16 | 0.00198 | 0.15544 | 16536 | 1 | 0 |
| Fit 64 | 0.07700 | 0.23094 | 16037 | 370 | 0 |
| Fit 256 | 0.34192 | 0.49523 | 14753 | 1496 | 0 |
| Same 256 zeroed | 1.33854 | 1.52484 | 11074 | 4866 | 37 |
| Same 256 mean | 0.29928 | 0.46117 | 14809 | 1421 | 0 |
| Same 256 constant gate | 0.35100 | 0.50687 | 14707 | 1499 | 0 |
| Independent zero 256 | 0.22744 | 0.38991 | 15118 | 1113 | 0 |
| Fit 512 | 0.85165 | 1.00143 | 13069 | 3078 | 0 |
| Fit 1024 | 1.75213 | 1.94185 | 10362 | 5562 | 0 |
| Same 1024 zeroed | 3.94300 | 4.18925 | 5041 | 10567 | 30 |
| Same 1024 mean | 1.67379 | 1.86689 | 10485 | 5456 | 0 |
| Same 1024 constant gate | 1.71323 | 1.90486 | 10561 | 5344 | 0 |
| Independent zero 1024 | 1.61777 | 1.79130 | 10822 | 5118 | 0 |

At 64 substitutions, KL worsens on every request against v16. Target top-choice rate drops by 2.872 points with a request-paired 95% interval for the change of [−3.256,−2.505]. At 256, fitting beats zeroing those same units on 64/64 requests. It beats the mean on only 9/64 and the independently chosen zero mask on 2/64. The [paired KL differences](../../bench/akita-opening-chain/results/affine-channels/contrasts.csv) versus those three controls are −0.997 [−1.037,−0.960], +0.043 [+0.032,+0.053] and +0.114 [+0.096,+0.135]. The latter two unfavorable effects persist at 1024. These are pointwise bootstrap intervals, without adjustment for comparisons.

Removing 64 out of 3072 gates saves 2.08% of live lookup occurrences. This does not remove a complete 1024-wide block in the earlier proof layout. A compact permutation might recover some of this work. The screen used full-width arithmetic and timed no proofs. It does not estimate task-level accuracy or isolate which layers, domain changes or correlated errors caused the reversal.
