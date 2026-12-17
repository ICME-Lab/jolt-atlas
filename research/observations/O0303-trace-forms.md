---
id: O0303
from: [I0598, F4000, F4001, F4002, F4003, F4004, F4005, F4006, F4007, O0299, O0301, O0302, E04236, E04238, E04239, E04241]
keywords: [H100, Qwen3-0.6B, trace forms, time projection, rotation, word grouping, memory tradeoff]
---

# Row coefficients save repeated work across 451 planes

The [H100 implementation](../../qwen3-proof/device/linear.cuh) shares factors across 1024 columns of each direction and 128 columns of each head. It prepares 57 × T records of four extension elements and 112 × 8 × T records of six. Padding still has coefficient zero with the earlier logical values. The [quartet addresses](../Akita/TraceLayout.lean) and sparse jump updates did not change.

The low ten coordinates of a range tree's final point define a common channel map for that tree's word planes. In the 128-word configuration all 57 direction quartets and 112 projection pairs stay inside their respective bands. Of 84 five-word groups only 37 and 63 cross. Even there the two inner and two final words each stay paired. If C is the channel map of the last pair, use C throughout the head and add back the first time coefficient times (C₀−C) and the sum of the middle two times (C₁−C) where necessary. [The factorization](../Akita/TraceForms.lean) covers any grouping of whole, aligned 128-word bands.

[One H100 80 GB with CUDA 13.2](../../bench/akita-opening-chain/results/qwen3-device/run66/machine.json) ran the [same program](../../bench/akita-opening-chain/results/qwen3-device/run66/cases.json) with and without `Q3_DIRECT_FORMS`. Values are [median milliseconds](../../bench/akita-opening-chain/results/qwen3-device/run66/replay.csv) of the fixed public history in each group. Other histories were interleaved with the new long replays.

| Sources | Coefficients | Replays | Trace | Total |
|---|---|---:|---:|---:|
| 1024 | Direct, before | 4 | 59.597 | 681.367 |
| 1024 | Shared row | 3 | 36.198 | 657.877 |
| 1024 | Direct, after | 4 | 59.629 | 682.050 |
| 244 | Shared row | 4 | 9.867 | 245.099 |
| 244 | Direct | 4 | 15.214 | 250.743 |

At 1024 sources the extra records occupied 91,815,936 bytes during coefficient construction. [The arena watermark](../../bench/akita-opening-chain/results/qwen3-device/run66/setup.csv) moved from 13,851,526,400 to 13,926,575,360 bytes, a smaller increase since other temporary allocations affect the maximum. The observed replay reservation remained 30,819,745,792 bytes.

All [sixteen retained packets](../../bench/akita-opening-chain/results/qwen3-device/run66/verified.csv) matched prior bytes, including the eight extra histories spanning powers of two. For the main 1001-target history the worker retained the first control and checked the SHA-256 of every later replay against it. [Strict responses](../../bench/akita-opening-chain/results/qwen3-device/run66/strict.csv), [malformed inputs](../../bench/akita-opening-chain/results/qwen3-device/run66/rejected.csv) and [reader controls](../../bench/akita-opening-chain/results/qwen3-device/run66/reader.csv) reproduced the earlier behavior. The same choice need not hold on devices with different memory limits.
