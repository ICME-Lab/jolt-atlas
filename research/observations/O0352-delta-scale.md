---
id: O0352
from: [I0623, I0625, I0628, I0649, F4253, F4265, F4266, F4458, F4459, F4460, F4461, O0331, O0333, O0336, O0350, E04635, E04636, E04641]
keywords: [Qwen3.5-0.8B, recurrence, column scale, divisibility, calibration, Gated DeltaNet, clipping, causal window, choice, perplexity]
---

# A low rounding proxy can miss clipping across 18 recurrent blocks

## Calibration on different histories

On [four 1,024-token validation windows](../../bench/akita-opening-chain/results/qwen4b/delta-valid.csv), track the maximum absolute post-convolution SiLU in each value column on the floating decoder. The [288 peak vectors](../../bench/akita-opening-chain/results/qwen4b/delta-peaks.csv) cover 18 blocks with 16 heads of width 128 each. At R=512 choose the [minimum squared-factor sum divided by G²](../intents/I0649-delta-scale.md) under the 80 percent guard. The [static plans](../../bench/akita-opening-chain/results/qwen4b/delta-plan.csv) include the largest-G alternative. See the [scalar bounds](../Akita/ProductWord.lean) for the feasible range of each variable and a counterexample to monotonicity.

All 288 heads admit plans in each family. Under integer divisibility 273 have gaps in their feasible G list, up to 277 missing values below the last. The proxy improves on the binary plan for 281 heads and ties on seven. Its pooled square root is 0.22747 of the common-scale control. Dropping divisibility gives 0.22015 with 1,141 nonintegral value multipliers. Only the binary and integer proxy optima enter this comparison.

## Propagation on fixed supplied prefixes

Use all eight [test histories](O0337-tied-quality.md). Replace the state update and post-write read at every recurrent layer. Use the [retuned gate table](../../bench/akita-opening-chain/results/raised-clock/retuned.csv), quantized cumulative clocks, rounded bounded directions and Q11 read. Retain the [integer FFNs](O0350-ffn-transfer.md), Q12 tied endpoints and all 8,184 prediction sites over the full vocabulary. Inputs to the recurrence, normalization before the projections, convolution, decay calculation, gate after the read, output projection and six full attention blocks retain floating components. Later drives depend on earlier changes.

| Rule | Live pairs | Clipped values | KL in nats | Changed winners | Margin ≥0.5 | Hits | Perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Checkpoint | | | 0 | 0 | 0 | 4,344 | 10.46489 |
| Single FFN with floating recurrence | | | 0.000717 | 105 | 0 | 4,333 | 10.45883 |
| Binary W=5 | 586,669,524 | 3,007 | 0.002234 | 152 | 2 | 4,338 | 10.49549 |
| Divisors W=5 | 586,652,537 | 3,316 | 0.002465 | 145 | 3 | 4,345 | 10.50284 |
| Divisors W=9 | 637,218,196 | 3,337 | 0.003683 | 191 | 5 | 4,340 | 10.50949 |

The [head records](../../bench/akita-opening-chain/results/qwen4b/delta-heads.csv) cover 301,989,888 values per arm. The W=5 integer schedule clips on 199 head identities, with a peak unbounded code of 42,979. The squared value distortion sums to 2,137.76. One head in layer 20 alone contributes 465.50 on wiki2. The 586,652,537 live pairs are 48.52% of the triangle over the eight histories. This is a count of mathematical interactions. The bank implementation advances all 1,024 time steps. The [layer reports](../../bench/akita-opening-chain/results/qwen4b/delta-layers.csv) retain the final state digest at every depth.

The [scores](../../bench/akita-opening-chain/results/qwen4b/deltaquality08.csv), [paired differences](../../bench/akita-opening-chain/results/qwen4b/deltapaired08.csv) and [positions](../../bench/akita-opening-chain/results/qwen4b/deltapositions08.csv.xz) are descriptive. The W=5 integer schedule has fewer changed winners than binary and higher KL. Changing from W=5 to W=9 worsens KL on all eight histories and changes both the retention rule and precision. Clipping is a possible source of error. These results do not isolate its effect, establish task performance, prove a whole integer decoder or measure GPU proving cost. See the [reproduction notes](../../bench/akita-opening-chain/research/qwen4b/README.md) and [follow-up](../intents/I0651-product-word.md).
