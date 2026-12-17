---
id: O0290
from: [I0588, O0288, O0289, F3931, F3932, F3933, F3934, E04182, E04184]
keywords: [CUDA Graphs, GKR, two poles, range check, copy coordinate, H100, byte equality, graph replay]
---

# Deferring the pole bit removed 88 ms from the full-history range check

Same 50 GB mount and CUDA 13.2 on two separately provisioned H100 80 GB workers. The [control](../../bench/akita-opening-chain/results/qwen3-device/run48/replay.csv) retained both shifted leaves through all folds. The [centered version](../../bench/akita-opening-chain/results/qwen3-device/run51/replay.csv) formed both parent layers directly, computed five weighted statistics on 16-bit words, folded one centered array and restored the copy bit for the last round. See [the field identities](../Akita/PoleAxis.lean). This changes neither the protocol nor the integer model.

| Shape | Control range ms | Centered range ms | Control wall ms | Centered wall ms |
|---|---:|---:|---:|---:|
| 244 / 151, one counter | 99.786 | 77.640 | 545.405 | 522.831 |
| 1024 / 1001, one counter | 383.617 | 295.648 | 1243.491 | 1153.930 |
| 1024 / 1001, split counters | 383.653 | 295.786 | 1238.432 | 1149.112 |

Each entry is the median of two successful runs in one process. For the large shape the tree heap fell from 8 to 4 GiB per sequential group. The whole [arena high water mark](../../bench/akita-opening-chain/results/qwen3-device/run51/setup.csv) remained 28,968,852,736 bytes because of the later trace phase. For 244 sources the arena mark fell from 10,179,598,592 to 7,287,804,416 bytes. The measurements include separate workers and few replays. They establish a practical comparison for this shape only.

[The first draft](../../bench/akita-opening-chain/results/qwen3-device/run50/failure.csv) failed independent verification. For an ordered quadruple it folded 0 with 1 and 2 with 3. The first difference was exactly the first use of that fold in all four packets. Folding 0 with 2 and 1 with 3 preserves the child index. After correction all four original proofs were byte-identical and [accepted independently](../../bench/akita-opening-chain/results/qwen3-device/run51/verified.csv). A one-token greedy example also passed strict checking. [Six malformed requests](../../bench/akita-opening-chain/results/qwen3-device/run51/rejected.csv) yielded error 1 with no result bytes before the original good replayed packet on the same graph. The [reader](../../bench/akita-opening-chain/results/qwen3-device/run51/reader.csv) also repeated the two positive and 28 negative checks.
