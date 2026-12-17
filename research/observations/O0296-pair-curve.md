---
id: O0296
from: [I0593, O0048, O0295, F3967, F3968, F3969, F3970, F3971, F3972, F3973, E04209]
keywords: [H100, Qwen3-0.6B, pair products, GKR, pole moments, memory traffic, checkpoint]
---

# Rebuilding the pair level saved about three milliseconds on the H100

[The M3 comparison](O0048-opening-peaks.md) paid additional time to omit a pair layer. Here both poles share the same packed words, and [the CUDA schedule](../../qwen3-proof/device/sumcheck.cuh) fuses the first regenerated fold with the following message. On ascent it writes four-word products directly. On descent both endpoints are already known. Three integer statistics over each eight-word group determine the curvature at both poles after projection. The constant uses an unsigned product with a separate sign because the [all-maximal pair](../Akita/PairCurve.lean) can exceed signed 64-bit range.

| 1024 sources, 1001 greedy predictions | Retain before | Rebuild | Retain after |
|---|---:|---:|---:|
| Replays | 3 | 4 | 3 |
| Range median ms | 222.204 | 219.053 | 222.235 |
| Total median ms | 861.860 | 858.172 | 861.130 |
| Transient peak B | 21,402,332,416 | 21,402,332,416 | 21,402,332,416 |

[The medians](../../bench/akita-opening-chain/results/qwen3-device/run58/replay.csv) were obtained on one H100 80 GB, CUDA 13.2 with split counters. Fresh processes used the same preparation schedule. The synthetic 1024-target top-20 control took 875.376 ms with rebuilding and 879.190 ms with retention. The 151-target sampled case took 345.513 and 345.774 ms. These short series cannot establish a general wall-time advantage.

The largest range heap went from 4 to 2 GiB per group. The [transient mark](../../bench/akita-opening-chain/results/qwen3-device/run58/setup.csv) decreased from 5,884,370,944 to 5,396,174,080 bytes on the 151-target sample. The trace still set the peak on the large input. The predicted 58 GiB difference in logical traffic is a count of explicit array accesses. Rebuilding adds arithmetic and the memory system may cache or combine accesses.

The [thirteen unique evaluation packets](../../bench/akita-opening-chain/results/qwen3-device/run58/verified.csv) matched [the previous implementation](O0295-fold-carry.md) byte for byte. [Reader controls](../../bench/akita-opening-chain/results/qwen3-device/run58/reader.csv) and [device rejection followed by recovery](../../bench/akita-opening-chain/results/qwen3-device/run58/rejected.csv) were unchanged. The fixed 1001-target history has 976 matches. The strict sampled history still reproduces all 151 decisions.
