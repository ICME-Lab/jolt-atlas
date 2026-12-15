---
id: O0075
from: [I0221, F1517, O0072, E01887]
keywords: [Akita, Q10, streamed product tree, checkpoint restoration, process footprint, attention, residual, p1001]
---

# Streaming both large checkpoint families lowered the median peak by 1.60 GB

The [nine requests](../../bench/akita-opening-chain/results/paired-memory/rotations.csv) on an Apple M3 Pro used one Metal producer, four Rayon threads, a single full-vocabulary p1001 input and the unchanged [direct reader](O0072-direct-bins.md) at target 120. Keep, top and large each ran once in every order position. The [117 public files](../../bench/akita-opening-chain/results/paired-memory/matches.csv) were identical to their thirteen counterparts from the earlier run. Each 305,381-byte proof verified all 1,001 predictions.

| Policy | Streamed families | Largest restored attention array | Largest restored residual array | Median process peak |
| --- | --- | ---: | ---: | ---: |
| keep | None | 1 GiB | 2 GiB | 9,632,407,360 B |
| top | Residual | 1 GiB | 1 GiB | 8,834,700,224 B |
| large | Attention and residual | 0.5 GiB | 1 GiB | 8,030,409,216 B |

The differences between keep and large within each block were 16.63%, 14.66% and 14.70%. The [checkpoint records](../../bench/akita-opening-chain/results/paired-memory/checkpoints.csv) show the extra early rounds. The [cumulative process watermarks](../../bench/akita-opening-chain/results/paired-memory/watermarks.csv) first reached the final value during the attention part in three of six streamed runs. A recorded marker can follow the allocation responsible for the increase. An array saving gives no guarantee of the same reduction in total footprint.

Low-priority Lean builds overlapped the second block. Blocks one and three took 87.91 and 87.61 s with keep and 86.60 and 86.95 s with large. These two local samples per policy leave the speed difference uncertain. No GPU-only peak was measured. The fraction cut and the earlier shared range tree remain large enough to constrain further reductions.
