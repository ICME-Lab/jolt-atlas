---
id: O0404
from: [I0750, I0751, F5574, F5575, F5576, F5577, F5578, F5579, F5580, F5581, F5582, F5583, F5584, F5585, F5586, F5587, F5588, F5589, O0394, O0403, E05333, E05337]
keywords: [Qwen3-4B-Instruct-2507, H100, trace grid, signed dot, paired lane, weighted GKR, Q4Head38]
---

# The mixed grid and paired gates save about 34 ms at 1024 positions

Use the [scalar last gate and row scan](O0403-scalar-leaf.md) on one [H100](../../bench/akita-opening-chain/results/qwen3-4b/run116/machine.json). Keep the statement, model pin, 24 prompt IDs, 1001 predicted IDs and the exact device transcript. Each [condition](../../bench/akita-opening-chain/results/qwen3-4b/run116/requests.json) starts a fresh process with history, space and three consecutive history requests. Report the [medians](../../bench/akita-opening-chain/results/qwen3-4b/run116/warmed.csv) of those final three for each metric separately, after setup. The complete interval includes request transfer, forward and proof work, packing and return. The throughput uses the 1001 predictions only.

| Trace implementation | Trace ms | Complete ms |
|---|---:|---:|
| Original | 85.66 | 966.03 |
| Fused tail | 81.47 | 959.47 |
| Two-round grid | 77.43 | 956.83 |
| Grid with short limb sums | 73.42 | 950.78 |
| Grid with fused tail | 72.64 | 950.58 |
| Grid with short sums and fused tail | 68.71 / 68.34 | 946.79 / 945.09 |

The [grid](../../bench/akita-opening-chain/research/qwen3-4b/lookahead.patch) uses 124 registers per thread with limb sums versus 84 with direct multiplications in the [assembly report](../../bench/akita-opening-chain/results/qwen3-4b/run116/compile.log). The earlier [fold-only failure](../../bench/akita-opening-chain/results/qwen3-4b/run115/fold.log) passed a count of pairs to a kernel expecting fields in its first half-fold. Run 116 supplies the full count. Omit all times from that failed case.

| Additional [paired kernels](../../bench/akita-opening-chain/research/qwen3-4b/weighted-lanes.patch) | Range ms | Lookup ms | Complete ms |
|---|---:|---:|---:|
| Scalar folds | 137.59 | 264.02 | 945.05 |
| Fraction folds | 138.53 | 255.26 | 938.15 |
| Initial curvature | 138.32 | 265.36 | 947.21 |
| Mixed terminal write | 138.57 | 258.89 | 942.01 |
| All | 138.22 / 137.67 | 247.88 / 247.82 | 930.44 / 929.07 |

The fraction fold uses 72 registers versus 96. The scalar fold on field inputs drops from 70 to 48 with a much smaller time change. The first curvature alone has no clear win. In combination the two [runs](../../bench/akita-opening-chain/results/qwen3-4b/run116/all.log) reach [1075.84 and 1077.42 predictions/s](../../bench/akita-opening-chain/results/qwen3-4b/run116/all2.log). The arena high point is 27,387,391,488 bytes and the device allocation delta 46,315,601,920. These are measurements on one workload and compiler. The two medians do not estimate latency tails.

Both test packets per condition and all eleven files of the seven other schedules match the [run 114 bytes](../../bench/akita-opening-chain/results/qwen3-4b/run114/packets.sha256) under Q4Head38. See [packet hashes](../../bench/akita-opening-chain/results/qwen3-4b/run116/packets.sha256), [reader checks](../../bench/akita-opening-chain/results/qwen3-4b/run116/reader.log), [native checks](../../bench/akita-opening-chain/results/qwen3-4b/run116/native.log) and [reader phases](../../bench/akita-opening-chain/results/qwen3-4b/run116/reader-phases.csv). The three-worker history median over four measured passes is 18.929 ms for 259407 bytes. The independent reader checks all predictions and the same 66 application controls and 11 native mutations fail. All scheduling changes are on the author. No claim here extends the local algebraic bounds to the entire argument or the 1024-position statement to longer requests.
