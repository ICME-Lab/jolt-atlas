---
id: O0302
from: [I0597, O0301, F3993, F3994, F3995, F3996, F3997, F3998, F3999, E04233, E04235, E04237]
keywords: [H100, uint16, histogram, shared memory atomics, double carry, multiplicity vector, CUDA]
---

# Counting two neighboring keys per atomic word saved about 17 ms before the first challenge

One H100 80 GB with CUDA 13.2 evaluated [the same 1024-source history](O0297-strict-response.md) in five groups. The time from request upload through return includes every prediction. The lead stage ends after writing the common header, trace image and frequency vector. A first draw then binds the vector. The [measurements](../../bench/akita-opening-chain/results/qwen3-device/run65/replay.csv) are medians in chronological order. The central group also processed other histories.

| Frequency pass | Replays | Lead ms | Total ms |
|---|---:|---:|---:|
| Global updates | 4 | 146.041 | 699.203 |
| Two half alphabets | 4 | 136.316 | 689.892 |
| Packed pairs | 3 | 128.231 | 681.055 |
| Two half alphabets | 4 | 135.362 | 685.685 |
| Global updates | 4 | 145.147 | 695.581 |

The global controls drifted by 3.62 ms in total. The lead reduction persisted against both controls. Four 244-source replays per method took 249.630, 252.715 and 254.232 ms respectively for packed, two-pass and global. These are complete replays with the ordinary timers. The 128 KiB dynamic shared allocation per block is specific to these [kernels](../../qwen3-proof/device/counts.cuh).

For the one-pass method, let B = 65536. A word holding counts l and h has residue l+B·h modulo B². Its low wrap count u is floor(l/B), and the full wrap count v is floor((h+u)/B). Thus the two digits plus B times their respective recorded wraps recover l and h+u. Subtract u once from the latter. A single low update can increment both credits. [The identities and bounds](../Akita/WordHistogram.lean) assume serialized updates to each atomic word, complete votes and all credits visible after the block barrier.

[Six synthetic arrays](../../bench/akita-opening-chain/research/qwen3-device/check-counts.cu) of 2³⁰ items exercised both methods. Every stripe agreed with the host count for every key, including [maximal concentration](../../bench/akita-opening-chain/results/qwen3-device/run65/counts.csv). Each synthetic stripe repeats the same counts. [Sixteen retained real and synthetic histories](../../bench/akita-opening-chain/results/qwen3-device/run65/verified.csv) agreed with previous packets byte for byte. Repeated executions including the three methods used SHA-256 comparisons. The [reader](../../bench/akita-opening-chain/results/qwen3-device/run65/reader.csv) and [device failure and recovery](../../bench/akita-opening-chain/results/qwen3-device/run65/rejected.csv) checks agreed with the earlier trial.
