---
id: O0410
from: [I0001, I0732, I0763, I0764, F5507, F5508, F5509, F5668, F5669, F5670, F5671, F5672, F5673, F5674, F5675, F5676, F5677, F5678, F5679, O0408, E05398, E05399, E05402, E05403]
keywords: [Qwen3-4B-Instruct-2507, H100, scalar GKR, short products, range proof, chained addition, CUDA, replay, Q4Head38]
---

# Small-integer statistics and two addition changes save 27 ms

Use the same [H100 class](../../bench/akita-opening-chain/results/qwen3-4b/run120/machine.json), registration, trace, prompts, native library and complete transaction as O0408. The [application changes](../../bench/akita-opening-chain/research/qwen3-4b/range-grid.patch) and [device arithmetic](../../bench/akita-opening-chain/research/qwen3-4b/columns.patch) are experimental. Each [timed process](../../bench/akita-opening-chain/results/qwen3-4b/run120/requests.json) covers history, space and three consecutive history requests. The denominator uses their last three host elapsed times after setup, from device upload to one final wait. There are 1024 source positions and 1001 predictions.

| Range schedule with original arithmetic | Full ms, first / second | Range ms, first / second |
|---|---:|---:|
| Ordinary | 905.778 / 904.362 | 138.258 / 137.648 |
| Restore after two rounds | 901.652 / 901.597 | 134.691 / 134.685 |
| Nine statistics | 900.805 / 899.623 | 133.091 / 132.582 |
| Nine statistics, split coordinates | 896.208 / 895.899 | 129.206 / 128.972 |

These are [per-process medians](../../bench/akita-opening-chain/results/qwen3-4b/run120/warmed.csv). Restoring four original words is useful even without changing the first two messages. Split the two prime coordinates over adjacent lanes while forming the nine weighted sums. Bias five signed statistics within the block. Remove the bias once, after summing a complete low equality table. Each such block is contained in a single pole region.

| Addition choices | Standard product ms | Four-limb product ms |
|---|---:|---:|
| Original | 905.778 | 911.737 |
| Chained wide add | 893.627 | 901.381 |
| Biased field add | 894.265 | 900.927 |
| Both additions | 887.358 | 892.486 |
| Both additions and split statistics | 877.888 | 882.983 |

Each of the [eight arithmetic binaries](../../bench/akita-opening-chain/results/qwen3-4b/run120/arithmetic.json) passed 327680 inputs against independently computed remainders. The four-limb formula lost in each matched comparison. The [fastest process](../../bench/akita-opening-chain/results/qwen3-4b/run120/grid6.log) gives 1140.236 predictions/s with 46315601920 device bytes and 27387391488 peak arena bytes. Its range, lookup and trace phases took 126.023, 220.132 and 62.221 ms. To reach 1500 the full time must fall by another 210.555 ms. No change to the verifier or the number of decisions contributes to the saving.

All timed outputs for the two prompts matched [O0408](../../bench/akita-opening-chain/results/qwen3-4b/run119/packets.sha256) byte for byte. Eleven other [packet checks](../../bench/akita-opening-chain/results/qwen3-4b/run120/packets.sha256) cover the split statistics path with the original arithmetic, including both paired outputs. The [three-worker history check](../../bench/akita-opening-chain/results/qwen3-4b/run120/reader-phases.csv) took 19.194 ms after registration and verified 259407 bytes. [66 application](../../bench/akita-opening-chain/results/qwen3-4b/run120/reader.log) and [11 native controls](../../bench/akita-opening-chain/results/qwen3-4b/run120/native.log) were rejected. The arithmetic combinations have only one process each. Check the fixed build on all inputs before replacing the release.
