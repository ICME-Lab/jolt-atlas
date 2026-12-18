---
id: O0396
from: [I0098, I0736, I0741, I0742, O0393, O0395, F5543, F5544, F5545, E05300, E05301]
keywords: [long context, H100, Qwen3-4B-Instruct-2507, filtered attention, zero plateau, panel occupancy, memory]
---

# Pruning at a failing shift removes 316 ms from the 8192-slot forward pass

Use the two mass profiles and the continuous teacher-forced input from [O0393](O0393-long-forward.md). In [run 106](../../bench/akita-opening-chain/results/qwen3-4b/run106/trials.csv) the forward path includes the full 36-layer body, one full vocabulary projection per position, greedy selection and the first panel's device audit copies. Initial weight preparation and vocabulary expansion, device downloads of diagnostics, real exponential comparisons and proof generation are outside these CUDA event intervals. The measured implementation retains per-layer projection buffers, one 1024-query score panel, one short application trace and explicit state history for the checked prefix.

The [search](../../bench/akita-opening-chain/research/qwen3-4b/fast_shift.cuh) uses integer reductions over the full row to evaluate a proposed shift. Keep at most 2048 distances whose current label at the failed lower bound is positive. Fall back to the full set when there are more. The proposal can miss the boundary. Both final sums are recomputed over the full original row. The [test](../../bench/akita-opening-chain/research/qwen3-4b/panel_check.py) checks the 26 runs' complete leader lists and sampled last-query gap digests against run 103, the 576 state digests, the full last row of run 102 on its registered input and matching all-head final gap digests within each shape and mass. No arithmetic guard fired.

| Positions | Full scan ms | Filtered ms | Of which attention ms | Live arena GiB | Fallback % |
|---:|---:|---:|---:|---:|---:|
| 1024 | 171.39 / 132.72 | 130.81 | 26.49 | 13.43 | 0 |
| 4096 | 752.30 | 676.92 | 276.81 | 14.52 | 0.037 |
| 8192 | 2277.64 | 1961.33 | 1165.82 | 15.99 | 1.237 |
| 16384 | 8666.80 | 7875.72 | 6293.52 | 18.93 | 4.813 |

Mass 4096, two trials per timed cell. Report their midpoint except for the first full scan, where both values are shown due to startup. The common 23 GiB reservation is part of the 32.57 GiB used on this H100. At 16384 the kernel with 64 distances per lane [uses 252 registers](../../bench/akita-opening-chain/results/qwen3-4b/run106/compile.log). With 32768 mass the filtered single trials take 134.01, 703.07, 2052.27 and 8213.45 ms. Fallback at 16384 reaches 18.19 percent there. These measurements do not estimate complete long-proof throughput.

## Count blocks in both directions

A separate [instrumented kernel](../../bench/akita-opening-chain/research/qwen3-4b/panel_shift.cuh) records the support mask in 32-by-32 query and key tiles. Count each aligned group of four positions if any has a positive predecessor. Include a whole group's cost across the causal edge. Exact single-site counts match the full-row zeros in run 103. The [fractions of causal sites paid](../../bench/akita-opening-chain/results/qwen3-4b/run106/groups.csv) cover all queries. The smaller count at a fixed width is always the query orientation here.

| Positions | Keys / queries at 4096 units | Keys / queries at 32768 units |
|---:|---:|---:|
| 1024 | .493 / .445 | .777 / .751 |
| 4096 | .230 / .200 | .502 / .469 |
| 8192 | .156 / .135 | .396 / .365 |
| 16384 | .099 / .085 | .288 / .263 |

For a fixed key, the folded attention weight uses one folded row intercept, one folded slope and one projected V. A partial group must treat its causal padding separately. Include the costs of sparse retrieval, the dense product and committed positions. The full prefix is less sparse than the final rows of [O0395](O0395-sparse-groups.md).
