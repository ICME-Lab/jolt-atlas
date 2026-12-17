---
id: O0295
from: [I0592, F3957, F3958, F3961, F3962, F3963, F3965, O0294, E04206]
keywords: [GKR, H100, Qwen3-0.6B, joint lookup, normalized carry, equality, paired pole, fused fold]
---

# The next GKR message can consume the current fold before a second load

On one H100 80 GB with CUDA 13.2 the [fused kernels](../../qwen3-proof/device/sumcheck.cuh) sampled the current challenge, folded the records, wrote them and at the same time accumulated one endpoint and a curvature for the next cubic. A normalized claim supplied the other endpoint. The prior equality prefix was tracked separately. A zero equality coordinate selects the opposite endpoint. Right-child numerators stayed in the shifted basis through the intermediate fraction rounds and returned to their original basis at the terminal.

| Input and schedule | Replays | Range ms | Joint lookup ms | Total ms |
|---|---:|---:|---:|---:|
| 1024 / 1001 greedy, separate before | 3 | 268.283 | 261.977 | 942.696 |
| 1024 / 1001 greedy, fused | 4 | 222.285 | 227.502 | 861.295 |
| 1024 / 1001 greedy, separate after | 3 | 268.198 | 261.732 | 941.538 |
| 244 / 151 sampled, separate | 3 | 70.690 | 67.435 | 363.476 |
| 244 / 151 sampled, fused | 2 | 59.059 | 61.236 | 345.209 |
| 1024 / 1024 synthetic, separate | 2 | 268.563 | 261.306 | 959.405 |
| 1024 / 1024 synthetic, fused | 2 | 222.581 | 227.310 | 878.822 |

[Per-phase medians](../../bench/akita-opening-chain/results/qwen3-device/run57/replay.csv) are separate from [setup](../../bench/akita-opening-chain/results/qwen3-device/run57/setup.csv). Each schedule started a fresh process. Both large histories used split accumulators. The short sampled case used single-word accumulators. The greedy split comparison bracketed the four fused replays with two separate groups. The other two inputs ran fused first. The greedy transient mark was unchanged at 21,402,332,416 bytes. The theoretical reduction in logical array reads excludes cache hits, register spills and partial sums. This intervention combined the carry, basis change and fused access pattern. The experiment does not assign a gain to each.

All thirteen [distinct packets](../../bench/akita-opening-chain/results/qwen3-device/run57/verified.csv) matched the [previous implementation](O0294-readout-grid.md) byte for byte. The reader accepted every evaluation. The sample and one-token demonstration passed strict checking. The large greedy example still had 976 matches. Synthetic rows agreed with the reference decisions on the supplied history. [Comparison counts](../../bench/akita-opening-chain/results/qwen3-device/run57/projection.csv), [reader controls](../../bench/akita-opening-chain/results/qwen3-device/run57/reader.csv) and [device errors](../../bench/akita-opening-chain/results/qwen3-device/run57/rejected.csv) were unchanged. These ordinary histories do not force Fiat–Shamir coordinates to vanish. See the [field identities](../Akita/FoldCarry.lean) for the zero-coordinate branch.
