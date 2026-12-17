---
id: O0291
from: [I0589, O0290, F3935, F3938, F3940, F3941, F3942, E04185, E04187]
keywords: [CUDA, GKR, endpoint reuse, pole cancellation, first round, H100, device proof]
---

# One difference sum per first round saved about 60 ms

[The five-statistic version](../../bench/akita-opening-chain/results/qwen3-device/run51/replay.csv) and [the inherited-endpoint version](../../bench/akita-opening-chain/results/qwen3-device/run53/replay.csv) used separate H100 80 GB workers at the same site, CUDA 13.2, the same registration and identical histories. Both ran the full reader checks. Each listed midpoint uses two replays.

| Shape | Earlier wall ms | Inherited wall ms | Earlier range ms | Inherited range ms | Earlier lookup ms | Inherited lookup ms |
|---|---:|---:|---:|---:|---:|---:|
| 244 / 151, one counter | 522.831 | 509.517 | 77.640 | 70.668 | 71.674 | 67.188 |
| 1024 / 1001, one counter | 1153.930 | 1094.109 | 295.648 | 268.003 | 295.493 | 266.594 |
| 1024 / 1001, split | 1149.112 | 1089.357 | 295.786 | 267.838 | 290.353 | 261.569 |

The terminal pair of each preceding layer is still present in the proof buffer. At scalar layers the next first round reuses it directly. At fraction layers the new tag projects the preceding four values. At the final factorization [F3940](../Akita/DeviceEndpoints.lean) also lets a kernel consume the raw sites and skip writing the unfolded factors. These changes were measured together. The timing difference cannot distinguish traffic from arithmetic savings.

All [five unique packets](../../bench/akita-opening-chain/results/qwen3-device/run53/verified.csv) were identical to their controls. All [six malformed inputs](../../bench/akita-opening-chain/results/qwen3-device/run53/rejected.csv) gave error 1 and zero bytes before a good replay, and the [reader checks](../../bench/akita-opening-chain/results/qwen3-device/run53/reader.csv) repeated their outcomes. [Setup](../../bench/akita-opening-chain/results/qwen3-device/run53/setup.csv) on a fresh attachment read converted weights in 2.331460 s (0.663 GB/s). Warm reads were 1.785–1.840 GB/s. The highest transient offset for the long history remained 28,968,852,736 bytes.
