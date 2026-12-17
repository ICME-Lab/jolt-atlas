---
id: O0301
from: [I0587, I0592, I0593, I0596, O0055, O0299, O0300, E04230, E04231]
keywords: [H100, CUDA graphs, device events, phase timing, range histogram, GKR, trace commitment, Akita openings]
---

# Where the complete H100 replay spends time

The [instrumentation](../../bench/akita-opening-chain/research/qwen3-device/detail.py) inserted external CUDA events into a staging copy of the [signed-source author](O0300-short-roots.md) for one H100 80 GB with CUDA 13.2. Event reads follow the ordinary completion barrier. Multiple invocations of each marked stage were summed in one replay. The [detail](../../bench/akita-opening-chain/results/qwen3-device/run64/detail.csv) and [whole phase](../../bench/akita-opening-chain/results/qwen3-device/run64/replay.csv) medians below use two one-row replays, three top-20 replays and three complete 1001-target greedy replays. The latter took 703.035 ms between two groups of three with extra events disabled at 699.259 and 698.564 ms. Treat these as a ranking within the instrumented build.

| Milliseconds per replay | 1 source | 244 sources | 1024 sources |
|---|---:|---:|---:|
| Native openings together | 88.30 | 95.13 | 108.41 |
| Trace commitment | 1.28 | 13.28 | 49.37 |
| Rebuilt pair levels | 0.98 | 9.82 | 39.28 |
| Trace coefficient construction | 0.08 | 8.11 | 34.85 |
| Last word levels | 0.85 | 7.60 | 30.40 |
| Range histogram and initialization | 0.08 | 5.92 | 26.57 |
| Matrix phase | 11.37 | 11.93 | 14.06 |

The sum of individual level medians for the 1024-row product descent was 77.26 ms across 25 distinct levels, with 10.47 ms in levels 0–11. The fraction descent took 85.56 ms across 26 levels, including 9.30 ms in levels 0–11. These costs exclude the extra bottom levels in the table and include both the arithmetic and the ordered transcript. The difference between consecutive marks can include intervening small calls. For example the trace forms include their setup. No result here isolates global memory traffic.

The [eight retained packets](../../bench/akita-opening-chain/results/qwen3-device/run64/verified.csv) matched the earlier complete run byte for byte. [Strict checks](../../bench/akita-opening-chain/results/qwen3-device/run64/strict.csv) and [reader controls](../../bench/akita-opening-chain/results/qwen3-device/run64/reader.csv) were unchanged. The absolute cost of the openings matters even on one row. The large input justifies a separate optimization of the public 16-bit frequency table.
