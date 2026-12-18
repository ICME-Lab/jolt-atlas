---
id: O0398
from: [I0743, I0744, F5550, F5552, F5553, F5554, F5555, O0391, O0397, E05306, E05308, E05310]
keywords: [linear leaf, H100, guarded histogram, search variance, CUDA, Qwen3-4B-Instruct-2507]
---

# A linear fraction leaf removes six GiB of live storage

[Run 109](../../bench/akita-opening-chain/results/qwen3-4b/run109/warmed.csv) uses [two guarded queries](../../bench/akita-opening-chain/research/qwen3-4b/hist22.patch) and the [corrected domain and occupancy grid](../../bench/akita-opening-chain/research/qwen3-4b/resident.patch). Use the same model registration, 1024 executed positions, 1001 greedy predictions and timing protocol as [O0397](O0397-guarded-words.md). One H100 80GB HBM3, CUDA 13.2. Include upload, both nonce searches, serialized reply and a single wait. Exclude model staging, registration and graph construction. Use the final three replays per process after one history and one space request.

| Measure | History A | History B |
|---|---:|---:|
| Proving ms | 1010.755 | 1009.277 |
| Predictions/s | 990.35 | 991.80 |
| Range ms | 139.516 | 138.976 |
| Lookup ms | 291.670 | 291.577 |
| Native openings ms | 147.398 | 147.345 |

The [reader](../../bench/akita-opening-chain/results/qwen3-4b/run109/reader-phases.csv) verifies the 259457-byte response in 19.077 ms on the M3 Pro with three workers after registration and warming. Both schedules and the paired prefix agree. All [request edits](../../bench/akita-opening-chain/results/qwen3-4b/run109/reader.log) and [native edits](../../bench/akita-opening-chain/results/qwen3-4b/run109/native.log) reject. The independent implementation uses [reader108.patch](../../bench/akita-opening-chain/research/qwen3-4b/reader108.patch) against the same pre-integration revision 504c00a9a as the application experiments.

The 2²⁸-site slab no longer stores a 16-byte weight and an eight-byte key after creating the pair leaves. The [lookup high water mark](../../bench/akita-opening-chain/results/qwen3-4b/run109/both.log) changes from 33474736128 to 27032023040 bytes. The overall arena peak is 27385294080 bytes. The 26 GiB reservation reduces device use from 54905536512 to 46315601920 bytes on this machine. The savings in live storage and reservation differ.

## Cost of the two searches

Vary only the declared limit from 1001 through 1024, keeping all token IDs and outputs fixed. Both public challenges change with the limit. The [924-block](../../bench/akita-opening-chain/results/qwen3-4b/run109/limits.csv) and [1584-block](../../bench/akita-opening-chain/results/qwen3-4b/run109/waves.csv) packets agree byte for byte on every input. [Check](../../bench/akita-opening-chain/research/qwen3-4b/guard_times.py) all 1001 predictions and require strict rejection of every longer limit. These responses end without a stop ID, so only the original limit is complete.

| Search grid | Min ms | Median ms | Mean ms | Max ms |
|---|---:|---:|---:|---:|
| 924 blocks | .819 | 9.915 | 9.963 | 22.965 |
| 1584 blocks | 2.220 | 11.530 | 12.523 | 29.568 |

These are the combined kernel times on 24 fixed prefixes. They do not predict the maximum over arbitrary inputs. The grid choice affects latency even at equal nonces. The registration, label semantics, 32 column totals, conditional local prices and whole-system caveats of I0743 and I0744 remain material.

[Run 108](../../bench/akita-opening-chain/results/qwen3-4b/run108/reader.log) used Q4Head36 inside a Q4Head37 seed. The normal reader rejected it. The [isolated diagnostic reader](../../bench/akita-opening-chain/research/qwen3-4b/reader108x.patch) describes only those bytes. Exclude that capture from protocol interoperability comparisons.
