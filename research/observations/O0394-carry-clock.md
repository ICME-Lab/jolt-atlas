---
id: O0394
from: [I0740, O0391, F5535, F5536, F5537, E05288, E05291, E05296]
keywords: [H100, field arithmetic, local array, CUDA, next pairs, carry, fraction tree, GKR]
---

# Selecting a local pointer costs about 50 ms on the 4B descent

With the same H100 and two-packet procedure as [O0391](O0391-byte-project.md), the initial [run 104](../../bench/akita-opening-chain/results/qwen3-4b/run104/warmed.csv) regressed even in the control. [Run 105](../../bench/akita-opening-chain/results/qwen3-4b/run105/warmed.csv) restores the old choice between computed endpoints and retains the pointer alternative in the same binary. These are complete proof medians of three warm replays per process. All twenty packets of each run match the corresponding reference and the reader accepts both cases in the combined arm.

| Selection and arithmetic | Range ms | Lookup ms | Whole ms |
|---|---:|---:|---:|
| Pointer | 227.86 / 228.48 | 369.17 / 369.23 | 1175.63 / 1177.55 |
| Values | 205.10 / 205.07 | 340.92 / 340.80 | 1125.52 / 1124.55 |
| Add left endpoint before folding | 204.06 | 339.54 | 1122.07 |
| Cross terms folded together | 204.47 | 340.48 | 1123.55 |
| Both | 203.94 / 204.67 | 361.40 / 361.47 | 1144.10 / 1146.12 |
| Both and suffix dot accumulation | 203.42 / 203.38 | 351.14 / 351.17 | 1133.31 / 1132.94 |

The [assembly report](../../bench/akita-opening-chain/results/qwen3-4b/run105/compile.log) shows 64 and 128 bytes of stack in the two pointer specializations of next_pairs on fields, mode 8. Every other compiled mode has zero stack there. Register counts for fractions on fields in modes 0, 1, 2, 3, 7 and 8 are 96, 88, 88, 80, 96 and 94. Fewer registers do not predict the best whole result. The interaction between the two folds has no identified cause.

The [host oracle](../../bench/akita-opening-chain/research/qwen3-4b/carry.cpp) checks the [arithmetic](../../bench/akita-opening-chain/research/qwen3-4b/carry.cuh) against unsigned 128-bit remainders. Online controls exercise the device carry chain. Retain the original expression. A change that saves about two ms in a single process has low priority against the remaining gap to 1500 predictions/s.
