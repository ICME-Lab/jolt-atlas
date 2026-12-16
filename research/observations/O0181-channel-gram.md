---
id: O0181
from: [I0406, I0411, I0418, I0432, I0443, I0453, I0458, I0459, F2736, F3143, F3144, F3145, F3149, O0170, O0178, O0179, E03253, E03254, E03262, E03263, E03264, E03265, E03266, E03268]
keywords: [Qwen3-0.6B, calibration shift, hidden channels, Gram matrix, concentration, prefix, massive activation, SiLU tail]
---

# The output error is concentrated in units and changes on new inputs

[Replay](../../bench/akita-opening-chain/research/channel-gram/README.md) the 28 v16 FFNs on their original inputs at all 22956 positions of the [64 fixed requests](O0170-swiglu-quality.md). The split integer products reproduced all 658194432 supplied scalar outputs. Apply each [O0179](O0179-affine-channels.md) mask separately to these same rows. Do not feed perturbed results into the next stage. Scores use the pre-rounding displacement in the Down output and the actual rounded v16 output as the reference for relative norms.

## Error before propagation

Among the 17375 positions predicting supplied targets, compare [four quantities](../../bench/akita-opening-chain/results/channel-gram/summary.csv). The shift is the average diagonal error divided by its value over 8192 WikiText-2 calibration positions. The joint ratio divides the squared norm after Down by the diagonal error. The mean share is the squared norm of the mean displacement divided by the mean squared norm. Relative displacement is the square root of the pooled displacement energy divided by the pooled reference energy. All aggregates sum over layers before division.

| Replacement | Shift | Joint ratio | Mean share | Relative displacement | Median layer relative |
|---|---:|---:|---:|---:|---:|
| Fit 64 | 50.55 | 1.001 | 4.8% | 7.94% | 10.30% |
| Fit 256 | 20.06 | 1.016 | 4.7% | 15.67% | 21.63% |
| Same 256 zeroed | 9.35 | 1.023 | 6.6% | 15.63% | 26.17% |
| Same 256 mean | 11.41 | 1.015 | 5.0% | 15.50% | 24.47% |
| Same 256 label | 18.07 | 1.015 | 4.7% | 15.57% | 21.50% |
| Independent zero 256 | 10.26 | 1.013 | 5.9% | 14.65% | 25.27% |

The [layer comparison](../../bench/akita-opening-chain/results/channel-gram/layers.csv) already favors the independent 256 deletions under a pooled metric on the target inputs. A median-of-layers metric ranks the fit higher. Zeroing the fit mask gave nearly the same pooled displacement as fitting but much worse downstream KL and 37 gap overflows. One local scalar cannot explain the whole response.

## Concentration

Independent [unit calculations](../../bench/akita-opening-chain/results/channel-gram/channels.csv) recomputed both the training and target diagonal scores on the same fixed masks. For fit 64, the ten most costly layer-unit pairs out of 1792 account for 54.71% of target diagonal loss, the first hundred for 91.55%. Four layers account for 67.10%. At layer 22 one selected unit contributes 71.00% of that layer’s loss.

The [largest request](../../bench/akita-opening-chain/results/channel-gram/concentration.csv) contributes only 4.18% and the largest position 0.21%. A single-digit input token occurs at 3021/17375 positions and accounts for 17.60% of the loss. At 256 substitutions the leading ten units still account for 35.96% of the fit error, 35.25% for independent deletions. This is a diagnosis after selection. Using these particular units to choose a new mask would contaminate the panel.

## The first position and clipping

The [cap events](../../bench/akita-opening-chain/results/channel-gram/caps.csv) occur in layers 2, 11 and 27, with 256, 141 and 4657 events. At each first position 13 labels are affected across all layers. Replacing the cap by the [identity tail](O0178-signed-gate.md) gives a pooled relative displacement of 56.98% on these 64 rows, dominated by layer 2. Among 17375 target positions it gives only 0.42%, despite 4054 events at 3527 positions. The ratio over all positions is 34.13%. The first positions share the same token. The panel has three common prefix tokens and a trie with 22745 nodes out of 22956 positions.

The high leverage is consistent with investigating [massive activations](https://arxiv.org/abs/2402.17762). It does not identify a causal attention sink or establish the result of removing the cap on full trajectories. A fixed first-position control and a last-layer-only change can separate the effects. Test separately on other architectures. No proof times or generated answers are inferred.
