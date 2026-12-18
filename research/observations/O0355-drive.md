---
id: O0355
from: [I0001, I0649, I0651, F4458, F4459, F4460, F4461, F4462, F4463, F4464, F4465, F4466, O0331, O0350, O0352, E04641, E04642, E04650, E04655, E04658, E04665]
keywords: [Qwen3.5-0.8B, Gated DeltaNet, positive tail, shifted word, feedback, clipping, SiLU, per-head calibration, integer recurrence]
---

# A single shifted word removes the observed value clips and the column scales

Use the [eight fixed histories and full vocabulary](O0352-delta-scale.md), 18 recurrent layers, integer feedback, rounded Q11 direction and single-pair FFNs. Keep the previous floating boundaries, including the production of the drive, output gate and six full attention blocks. Use W=5 with the same clocks. In the last four rows below keep the value unit 1/3072 and spend successive low bits on precision. At gain one translate the physical word by −1024. The [product bound](../Akita/ProductWord.lean) needs a bounded effective innovation value even when it is odd. The SiLU lower bound protects the lower endpoint analytically, while positive saturation remains possible.

| Rule | Value clips | KL in nats | Changed winners | At margin ≥0.5 | Hits | Perplexity |
|---|---:|---:|---:|---:|---:|---:|
| Checkpoint | | 0 | 0 | 0 | 4,344 | 10.46489 |
| Prior int5 | 3,316 | 0.002465 | 145 | 3 | 4,345 | 10.50284 |
| Common fit | 27 | 0.000955 | 119 | 0 | 4,333 | 10.47710 |
| Gain 16 | 0 | 0.014795 | 488 | 40 | 4,314 | 10.51368 |
| Gain 2 | 0 | 0.001164 | 131 | 0 | 4,346 | 10.48508 |
| Shifted word | 0 | 0.000964 | 129 | 0 | 4,339 | 10.47604 |
| Shifted word with R=896 | 0 | 0.000967 | 129 | 0 | 4,339 | 10.48131 |

The [head records](../../bench/akita-opening-chain/results/qwen4b/drive-heads.csv) include 301,989,888 values per arm. At R=512, the gain-16, gain-2 and shifted variants give total squared value errors of 685.24, 10.6904 and 2.66866. The shifted values range from −855 to 57,254 against a legal interval of [−1024, 64511]. There are 586,580,572 live pairs. The largest post-write direction divisor drops from 6,032,346,169 in int5 to 99,185,370. All observed shifted divisors fit 32 bits.

## A separate control for key precision

In the [same replay](../../bench/akita-opening-chain/results/qwen4b/drivequality08.csv) use int5 with both directions rounded at one quarter of their radii and restored by four. The KL is 0.003772, against 0.003683 in the prior int9. Refining just the key brings this to 0.002668, then also refining the query gives the original 0.002465. Changing W alone in a comparison of the default profiles would confound horizon and resolution. Realized drives also move at later layers.

In the [paired join](../../bench/akita-opening-chain/results/qwen4b/paired-paths.csv), the shifted word lowers KL in eight of eight windows relative to int5 but loses six hits net. A descriptive central 95% interval over 20,000 whole-window resamples for the KL difference spans −0.003357 to −0.000311. The analogous intervals comparing word with the common fit or R=896 both cross zero. Favor the calibration-free R=512 for the next equations. Neither the observed coverage nor the [score panel](../../bench/akita-opening-chain/results/qwen4b/drivepositions08.csv.xz) certifies a full decoder, quality on other inputs or transfer to other architectures. See [commands](../../bench/akita-opening-chain/research/qwen4b/README.md) and [the proposed rules](../intents/I0651-product-word.md).
