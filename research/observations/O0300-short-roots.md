---
id: O0300
from: [I0596, F3986, F3987, F3988, F3989, F3990, F3991, F3992, O0297, O0299, E04226, E04227, E04228, E04229]
keywords: [signed prefix, int16, implicit zeros, H100, native commitment, zero padding, opening memory, CUDA]
---

# Three signed prefixes avoid 11.52 GiB of device storage

The [H100 trial](../../bench/akita-opening-chain/results/qwen3-device/run63/cases.json) used CUDA 13.2 and one executable. The canonical control sets `Q3_CANONICAL=1`. Both paths used [the same folds](O0299-trace-layout.md) and parallel openings. At 1024 sources with split counters and [1001 exact predictions](O0297-strict-response.md), the arena peak stayed at 13,851,526,400 bytes. [Reservation](../../bench/akita-opening-chain/results/qwen3-device/run63/replay.csv) fell from 43,190,845,440 to 30,819,745,792 bytes. Three signed replays had median wall time 698.619 ms. Groups of four before and after took 706.233 and 706.467 ms. Other histories ran between signed replays.

| Root | Original field words | New int16 words allocated | Saving in bytes |
|---|---:|---:|---:|
| Model | 1024 × 2²⁰ | 0 | 8,589,934,592 |
| Trace | 512 × 2²⁰ | 451 × 2²⁰ | 3,349,151,744 |
| Histogram | 256 × 2¹⁸ | 200 × 2¹⁸ | 432,013,312 |

The 737 physical model planes are already present for inference. The three differences exactly account for the change in the observed reservation. [Setup](../../bench/akita-opening-chain/results/qwen3-device/run63/setup.csv) reports a smaller absolute number before replay. For the 244-source sampling case, the replay reservation fell from 28.47 to 19.29 GiB. This experiment used an 80 GB card throughout.

The [source change](../../qwen3-proof/device/signed-roots.patch) shares one read rule across commitment, packing and fold response. The [proof](../Akita/ShortRoots.lean) covers the signed decode, complete zero suffix and partial final block under explicit conditions on the coefficient map. A [host check](../../bench/akita-opening-chain/research/qwen3-device/roots.cpp) covers all signed words. The read rule applies only to the initial dense polynomial. The field layout of recursive data and the public model corrections are unchanged.

All 16 [retained packets](../../bench/akita-opening-chain/results/qwen3-device/run63/verified.csv) matched prior bytes. The worker kept the first canonical packet for the main response and checked the signed replays against its SHA-256. [Strict response checks](../../bench/akita-opening-chain/results/qwen3-device/run63/strict.csv), [reader controls](../../bench/akita-opening-chain/results/qwen3-device/run63/reader.csv) and [malformed device requests](../../bench/akita-opening-chain/results/qwen3-device/run63/rejected.csv) agreed with the earlier runs. This checks those concrete executions. The mathematical identities alone do not certify all native memory accesses.
