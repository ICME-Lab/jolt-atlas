---
id: O0336
from: [I0624, I0625, I0628, O0332, O0333, E04482, E04483, E04485, E04487]
keywords: [Qwen3.5-0.8B, teacher forcing, recurrent layer, column scales, propagation, final logits, perplexity, KL divergence]
---

# The first recurrent layer changes eight of 8,184 top choices with the selected scales

Reproduce the [frozen first-layer intervention](O0333-column-plan.md) on six WikiText-2 and two GSM8K windows of 1,024 tokens. Keep all windows fixed. Each contributes 1,023 next-token targets. The continuous drive and the candidate directions use the same projections and gates. Replace only the computed first recurrent contribution before the first MLP. Keep the rest of that block, the following 23 blocks, normalization and all 248,320 output rows on the stored [language weights](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) promoted to FP32. The recurrent intervention uses the earlier integer computation with a float64 interface, cast to FP32 at the shared residual. Use MLX on Apple GPU for propagation. Reduce probability metrics in float64.

| Layer-zero drive | Relative final hidden error | Mean KL in nats | Changed winners | Target hits | Perplexity |
|---|---:|---:|---:|---:|---:|
| Continuous | 0 | 0 | 0 | 4,344 | 10.46489 |
| MLX control | 0.000237% | 2.45e−11 | 0 | 4,344 | 10.46489 |
| Q10, W=9 | 3.175013% | 0.00158114 | 147 | 4,349 | 10.47540 |
| Previous schedule | 1.248771% | 0.00020128 | 49 | 4,337 | 10.47002 |
| Common 896 | 0.448391% | 0.00003088 | 20 | 4,346 | 10.47052 |
| Weighted 512 | 0.270299% | 0.00001233 | 8 | 4,344 | 10.46960 |
| Selected on demo | 0.265713% | 0.00001202 | 8 | 4,344 | 10.46954 |

Hidden errors are pooled after final normalization. KL uses the continuous distribution first. For the selected schedule the pooled hidden error was 0.383829% before the first MLP, 0.465832% after it and 0.245412% before final normalization. All eight winner changes fall among the 36 positions with a reference margin below 0.01. The largest changed margin is 0.007826. One target gain and one loss cancel. The measured 0.04443% increase in perplexity is a paired point estimate. Winner retention, matching recorded text and preserving probabilities answer different questions.

The [decoder](../../bench/akita-opening-chain/research/qwen35-transfer/decoder.py) reuses [hashed byte ranges](../../bench/akita-opening-chain/results/qwen35-transfer/decoder-ranges.csv) and the [recorded MLX implementation](../../bench/akita-opening-chain/results/qwen35-transfer/decoder-code.csv). The replay matched 552 saved integer head digests. A [128-token prefix](../../bench/akita-opening-chain/results/qwen35-transfer/decoder-prefix.csv) agreed with its counterpart in the full MLX history to 2.25e−6 relative error. Sampled first and last projection rows differed from FP64 by at most 1.69e−5. See [depths](../../bench/akita-opening-chain/results/qwen35-transfer/decoder-trace.csv), [metrics](../../bench/akita-opening-chain/results/qwen35-transfer/decoder-metrics.csv) and [margins](../../bench/akita-opening-chain/results/qwen35-transfer/decoder-margins.csv). These are teacher-forced diagnostics of one recurrent operation. They do not establish whole-decoder quantization quality, answer accuracy, proof feasibility or prover performance.
