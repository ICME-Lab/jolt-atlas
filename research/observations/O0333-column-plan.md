---
id: O0333
from: [I0450, I0624, I0625, F4263, F4264, F4265, F4266, F4267, O0138, O0332, E04466, E04467, E04469]
keywords: [Qwen3.5-0.8B, channel calibration, value activation, key window, mixed precision, query radius, WikiText-2, GSM8K, clipping]
---

# Forty channels with distinct multipliers reduce the error of a trained recurrent layer

Use [layer zero](O0332-trained-heads.md), the earlier fixed per-head lifetimes, gain 16 and the same 4096 value cap. Measure the same final residual RMS discrepancy with float64 operations on the stored checkpoint. The post-write numerator lᵢ now enters the direction calculation as aᵢ lᵢ. The [weighted budget](../Akita/ChannelScale.lean) suffices without increasing the direction divisor limit. This is still a numerical test of a single layer.

## Freeze the choices

Re-encode the [previous validation file](O0138-grid-operators.md) with the 0.8B tokenizer. Measure absolute V peaks over the public demo and four 1,024-position validation windows starting at 16,000 + 20,000i, i=0,…,3. Keep the rest of the network fixed. For each common R and each head, maximize integer G in [1,1170] subject to the two static conditions

    tᵢ = 64G/aᵢ,     peakᵢ tᵢ ≤ 0.8·4096
    Σ aᵢ² ≤ floor(128·(274341036032·4097 / (512·511·R·4646000))²).

Use the least fitting aᵢ among powers of two from 1 to 64. In the common-scale control allow aᵢ=1 only and recompute G. In each head choose the lowest post-gate RMS on the demo among the five weighted schedules and the common-scale control at R=896. The [static plan](../../bench/akita-opening-chain/results/qwen35-transfer/column-plan.csv) selects eleven heads at R=512 and five at R=768. There are 40 columns with nonunit multiplier. Their purpose is to give large channels more room. The 2,008 ordinary columns can then take finer steps. Overall integer value scales range from 572 to 47,040. All choices stay fixed for inference.

## Separate test streams

Use the earlier common test files with [these hashes and preprocessing](../../bench/akita-opening-chain/research/qwen35-transfer/column.py). Take 1,024 positions per window at 16,000 + 30,000i for i=0,…,5 on WikiText-2 test and at 0 and 40,000 on concatenated GSM8K test question-answer pairs. Each window starts from zero. Aggregation divides the norm of all concatenated discrepancies by the norm of all concatenated reference residuals. Clip counts cover all 16,777,216 V elements on these eight windows.

| Scale | R | WikiText-2 | GSM8K | Pooled | Clipped |
|---|---:|---:|---:|---:|---:|
| Q10, W=9 | 896 | 5.623% | 7.410% | 6.076% | 8,485 |
| Earlier fitted heads | 896 | 1.914% | 2.023% | 1.940% | 535 |
| Common per head | 896 | 0.680% | 0.758% | 0.699% | 0 |
| Common per head | 512 | 0.684% | 0.763% | 0.703% | 0 |
| Weighted | 896 | 0.447% | 0.542% | 0.471% | 0 |
| Weighted | 768 | 0.372% | 0.476% | 0.398% | 0 |
| Weighted | 512 | 0.352% | 0.476% | 0.384% | 11 |
| Weighted | 256 | 0.383% | 0.759% | 0.494% | 33 |
| Weighted | 128 | 0.505% | 0.914% | 0.622% | 94 |
| Selected on demo | 512 or 768 | 0.356% | 0.466% | 0.384% | 0 |

At R=512 the common and weighted controls share query and key directions exactly. The change from 0.703% to 0.384% isolates the changed value scales and their restoration. Decreasing R further can hurt. On the earlier arithmetic history the weighted version at 256 gave 1.72% error versus 0.37% at 512. The mixed assignment has slightly higher pooled error than uniform 512 before rounding. The observations do not select a universally preferred schedule.

[Per-head records](../../bench/akita-opening-chain/results/qwen35-transfer/column-heads.csv) and [summary](../../bench/akita-opening-chain/results/qwen35-transfer/column-summary.csv) include the four original histories and both earlier-grid controls. Their normalized integer outputs reproduced the checked controls. The two physical conversions agreed exactly in float64, and the Q11 distance check held. The largest read band was 17. A full proof would still need to bind the input scales, clips, filter, clocks, directions and public diagonal. No decoder task scores, proof sizes or throughput follow from the layer measurements.
