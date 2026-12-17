---
id: O0299
from: [I0590, I0595, F3979, F3980, F3981, F3982, F3983, F3984, F3985, O0293, O0298, E04221, E04222, E04223, E04224]
keywords: [H100, CUDA, in-place fold, memory peak, trace reduction, moment sumcheck, integer decoding, workspace]
---

# Two product reductions share a single-array method

On an H100 80 GB with CUDA 13.2, two comparisons used the same [public greedy history](O0297-strict-response.md) with 1,024 source rows and 1,001 targets. Split counters and [cyclic parity](O0298-state-parity.md) were common. Each comparison used three warm replays of the new implementation between two groups of four control replays. Other histories were interleaved in the middle group.

| Measured quantity | Original | Compact trace | Both compact |
|---|---:|---:|---:|
| Maximum arena offset in bytes | 21,402,332,416 | 16,176,280,320 | 13,851,526,400 |
| Reserved device memory in GiB | 51.896 | 51.896 | 40.225 |
| Trace median ms | 64.306¹ | 59.739 | 59.736 |
| Moment median ms | — | 19.681² | 15.907 |
| Complete median ms | 714.710 / 714.588 | 709.874 | 706.713 |

¹ Later control of the [first comparison](../../bench/akita-opening-chain/results/qwen3-device/run61/replay.csv). ² Earlier control of the [second comparison](../../bench/akita-opening-chain/results/qwen3-device/run62/replay.csv). The second comparison had complete control medians of 709.744 and 709.771 ms.

The [trace](../../qwen3-proof/device/linear.cuh) uses 451 planes. Every group of four weights belongs to one thread, with its two pairs in different halves. The first fold consumes two integers and two weights per pair, writes two fields in place and computes the next message. The second challenge compacts the result into the lower half. [The address proof](../Akita/TraceLayout.lean) also covers each sparse jump. The direction kernel emits at most one jump per column. [Padding](../Akita/TraceBias.lean) still contributes the logical offset in centered planes.

The [first comparison](../../bench/akita-opening-chain/results/qwen3-device/run61/setup.csv) kept the original reservation. The peak moved to the 197 moment columns. The [second implementation](../../qwen3-proof/device/moments.cuh) decodes those left factors from 57 directions, 84 Q/K vectors and 56 causal query tiles with zero padding. It reuses the same two-fold reduction. [Cumulative watermarks](../../bench/akita-opening-chain/results/qwen3-device/run62/setup.csv) through lookup, moments and trace show that moments no longer raise the lookup peak of 12,759,754,496 bytes. The [smaller reservation](../../qwen3-proof/device/main.cu) accounts for the largest disjoint workspace and includes margin. It can fail on other builds. The measurement is a change in device usage relative to an initialized process.

The [16 retained packets](../../bench/akita-opening-chain/results/qwen3-device/run62/verified.csv) matched prior bytes. For the fresh response the worker saved the first control and matched SHA-256 on every later replay including the new implementation. All [request checks](../../bench/akita-opening-chain/results/qwen3-device/run62/strict.csv), [reader controls](../../bench/akita-opening-chain/results/qwen3-device/run62/reader.csv) and [device rejections](../../bench/akita-opening-chain/results/qwen3-device/run62/rejected.csv) agreed. The eight synthetic shapes matched independent integer reports. These results do not assert universal coverage of the guard limits or compatibility with a smaller GPU.
