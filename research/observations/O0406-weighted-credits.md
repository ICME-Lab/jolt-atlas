---
id: O0406
from: [I0757, F5616, F5617, F5618, F5619, F5620, F5621, F5622, F5623, F5624, O0403, O0404, E05354, E05358]
keywords: [Qwen3-4B-Instruct-2507, Q4Head38, H100, weighted histogram, 64-bit credit, centered projection, attention scalar]
---

# The whole-word credits and two short reductions reach 1104 predictions per second

Start with the mixed grid and all four paired kernels of O0404. The [trial](../../bench/akita-opening-chain/research/qwen3-4b/credit.patch) changes the author only. Each [timed condition](../../bench/akita-opening-chain/results/qwen3-4b/run117/requests.json) uses a fresh process on the [same H100](../../bench/akita-opening-chain/results/qwen3-4b/run117/machine.json), alternating history and space before three consecutive history requests. Take the [median of those three](../../bench/akita-opening-chain/results/qwen3-4b/run117/warmed.csv) separately for the complete transaction and for each phase. The history has 24 prompt IDs, 1024 executed positions and 1001 prediction checks. Include upload, all inference and proof work, and return. Exclude setup, disk access and independent reading.

| Change | Lookup ms | Matrix ms | Complete ms |
|---|---:|---:|---:|
| Control at start and end | 247.42 / 247.47 | 30.89 / 30.89 | 929.87 / 929.86 |
| Whole-word credits | 236.36 / 236.64 | 30.90 / 30.88 | 918.77 / 920.12 |
| Credits for gate only | 243.06 | 30.85 | 926.65 |
| Credits for gap only | 240.89 | 30.86 | 924.21 |
| Packed high limbs | 243.08 | 30.88 | 925.45 |
| Centered signed limb projections | 244.71 | 29.04 | 925.90 |
| Scale attention after row reduction | 240.49 | 30.87 | 923.77 |
| Both dot changes | 237.37 | 29.04 | 917.84 |
| Both and packed highs | 232.99 | 29.04 | 913.27 |
| Both and whole-word credits | 226.42 | 29.03 | 906.34 |

The [last combination](../../bench/akita-opening-chain/results/qwen3-4b/run117/combo.log) takes 905.449, 906.342 and 906.999 ms for those three requests. Its device allocation is 46313504768 bytes and arena high water is 27387391488 bytes. At 1104.439 predictions/s, another 239.009 ms would have to come off the median for 1500. The experiment does not resolve differences of a few tenths of a millisecond. With 4194317 contributions to a single destination, the two new decoders and the split control all matched the [wide integer and independent arithmetic checks](../../bench/akita-opening-chain/research/qwen3-4b/query_cost.py).

Both [packet hashes](../../bench/akita-opening-chain/results/qwen3-4b/run117/packets.sha256) in every timing condition matched the v114 bytes. The [reader](../../bench/akita-opening-chain/results/qwen3-4b/run117/reader.log) accepted all 1001 predictions. It rejected the same 66 application edits. The [native controls](../../bench/akita-opening-chain/results/qwen3-4b/run117/native.log) rejected all eleven edits. The [instrumented reader](../../bench/akita-opening-chain/results/qwen3-4b/run117/reader-phases.csv) median was 20.141 ms for 259407 bytes. The comparison does not estimate a whole-protocol security level.
