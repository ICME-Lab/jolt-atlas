---
id: O0202
from: [I0488, I0489, I0490, O0170, O0201, E03480, E03483, E03485]
keywords: [Qwen3, SwiGLU, Gate calibration, integer square, modular wrap, fixed histories, grid scale]
---

# A channel scale improves the integer fit, but a few large outputs can invalidate a narrow window

Use the [same fit and held requests](O0201-cubic-read.md), eight layers and digest-checked square masks of 1024 channels per layer. Each configuration uses 11514 held positions × 8 layers × 1024 outputs. Evaluate the Down increment at the original v16 inputs, omitting the skip. Round to Q10. Use [I0490](../intents/I0490-integer-cubic.md) with either curvature scaling or m=2^floor((r−3)/2). Reconstruct the full original output exactly for every held coordinate. Use 2^64−59 and a signed output width 64−k for each modular reduction.

The [summary](../../bench/akita-opening-chain/results/integer-cubic/summary.csv) covers 13 bit allocations and both Gate scales. Pooled error divides the norm of the displacement by the norm of the archived rounded outputs. Here ordinary refers to the single unbounded rounding, cyclic to a joint modular rounding and split to an ordinary retained plus a modular selected result.

| scale | k | Up | Down | ordinary | cyclic | joint changes | split | selected changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 40 | 14 | 9 | 14.88% | 14.88% | 0 | 14.88% | 0 |
| curvature | 40 | 14 | 9 | 4.78% | 4.78% | 0 | 4.78% | 0 |
| curvature | 44 | 16 | 10 | 4.50% | 31.70% | 32 | 4.50% | 0 |
| curvature | 46 | 16 | 10 | 4.35% | 93.47% | 14882 | 4.35% | 0 |
| curvature | 48 | 16 | 10 | 4.31% | 89.42% | 94605 | 5.67% | 482 |

The [per-layer results](../../bench/akita-opening-chain/results/integer-cubic/layers.csv) show a median ordinary relative error of 7.23% for the second row versus 11.03% for the first. For curvature at k=46 only layer 27 had joint changes. Its maximum ordinary output magnitude was 2547.08 in real units, against 108.35 for the selected contribution alone. The signed window half-width is 128. At the same setting 23584257 of 94322688 ordinary outputs differ after two separate roundings. Rounded RMS summaries conceal these differences.

The [experiment](../../bench/akita-opening-chain/research/integer-cubic/README.md) uses integer replay with a second scalar check on samples. It compares isolated local errors on existing states. No downstream logits, task accuracy or proof cost was measured. Zero changes here does not establish a universal lift or safety once the skip is included.
