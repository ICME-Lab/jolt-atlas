---
id: O0399
from: [I0742, I0744, F5543, F5544, F5545, O0396, O0398, E05311, E05314]
keywords: [shift search, exact crossing, warp queue, integer mass, H100, 1000 TPS]
---

# Transferring a long-row search cuts a complete proof below a second

[Run 110](../../bench/akita-opening-chain/results/qwen3-4b/run110/warmed.csv) on one H100 80GB HBM3 retains the precise 1024-slot model, proof and verifier of [O0398](O0398-linear-leaf.md). Each process first receives history and space. These are medians of the next three history proofs. The trial adds device timestamps, including around the shift kernel in every layer. [The breakdown](../../bench/akita-opening-chain/results/qwen3-4b/run110/parts.csv) sums kernel intervals per request before taking the median. Initialization, registration and graph capture are excluded. The two guard searches and the return are included.

| Shift | Forward ms | Proof ms | Predictions/s |
|---|---:|---:|---:|
| Prior 256 threads | 160.13 / 160.71 | 1008.90 / 1011.57 | 992 / 990 |
| 32 threads | 151.43 | 1002.85 | 998 |
| 128 threads | 149.53 | 999.88 | 1001 |
| 32 with proposals | 147.21 | 996.06 | 1005 |
| 128 with proposals | 142.14 / 142.12 | 992.67 / 992.42 | 1008 / 1009 |
| 128 with proposals and a warp queue | 142.08 | 987.21 | 1014 |

The [implementation](../../bench/akita-opening-chain/research/qwen3-4b/shift-test.patch) keeps the maximum in 64 bits and bounds all trial distances before using 32-bit row sums. A logarithm predicts up to four trials. Only the exact integer mass moves either boundary. Complete with integer bisection, checking both sides of the chosen shift. The 36 shift kernels take 7.820 ms for the queue variant versus 26.247 ms in the first control.

For each search an atomic counter assigns consecutive groups of 32 nonces to warps. Once a later group has found an answer, every smaller group has already been assigned. All outstanding groups finish or observe an earlier solution. A global minimum gives identical bytes. Scrub the high counter before emitting. The two searches together have median 3.346 ms on [24 limit variants](../../bench/akita-opening-chain/results/qwen3-4b/run110/limits.csv) versus [6.352 ms](../../bench/akita-opening-chain/results/qwen3-4b/run110/waves.csv) with half the static grid and 9.915 ms with the full grid in run 109. This sample does not bound tail latency.

All [matched packets](../../bench/akita-opening-chain/results/qwen3-4b/run110/packets.sha256) are identical to run 109. The [reader](../../bench/akita-opening-chain/results/qwen3-4b/run110/reader.log) accepts both histories. The 1013.97 figure counts 1001 predicted tokens and includes the terminal prediction. At 1500 the allowance is 667.33 ms. Removing even the entire 290.22 ms lookup leaves about 697 ms. The remaining 147.44 ms opening, 136.52 ms range and 85.68 ms trace merit separate study.
