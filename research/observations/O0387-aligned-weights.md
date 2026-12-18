---
id: O0387
from: [I0734, O0386, E05264, F5510, F5511, F5512, F5513]
keywords: [Qwen3-4B-Instruct-2507, sumcheck, GPU prover, aligned tile, weight cache, equality suffix, memory footprint]
---

# A common high factor saves time without enlarging the arena

[Run 99](../../bench/akita-opening-chain/results/qwen3-4b/run99/warmed.csv) uses one H100 80GB HBM3 with CUDA 13.2. The [trial](../../bench/akita-opening-chain/research/qwen3-4b/block-weights.patch) uses one binary with switches during graph construction. Each of the eight independent processes submits history and space once and then history three times. Entries give the median of the final three whole replays in each process, including the input and output. The second set of four starts with the combined variant and ends with the control. Registration and graph construction are outside the interval.

| Change | First ms | Second ms | Range ms in second | Lookup ms in second | Allocated bytes |
|---|---:|---:|---:|---:|---:|
| Control | 1345.573 | 1345.785 | 214.456 | 373.707 | 60259565568 |
| Aligned tiles | 1334.611 | 1332.344 | 204.244 | 371.209 | 60259565568 |
| Signed keys and weight cache | 1321.825 | 1322.032 | 213.669 | 351.375 | 74218209280 |
| Both | 1309.261 | 1309.908 | 204.268 | 348.556 | 74218209280 |

The combined version reaches 764.2 to 764.6 predictions per second. Joined proof bytes match run 98 for both [recorded packets](../../bench/akita-opening-chain/results/qwen3-4b/run99/packets.sha256) in every process. The [independent reader](../../bench/akita-opening-chain/results/qwen3-4b/run99/reader.log) accepts both. Timing repeats are from one lease and only these two requests have byte controls. The weight experiment includes signed keys and row precomputation together. It does not isolate the gain from retaining every occurrence weight.
