---
id: O0292
from: [I0587, O0291, F3912, E04188, E04190]
keywords: [CUDA streams, parallel openings, H100, native Akita, proof serialization, mapped host memory, GPU residency]
---

# Three independent Akita openings brought the full-history evaluation below one second

One H100 80 GB ran both schedules in the same lease with the same resident model format, CUDA 13.2 and fixed history. In the [concurrent schedule](../../qwen3-proof/device/main.cu), the trace completion event follows binding all three queries, high coordinates and session inputs. Two nonblocking streams wait for that event. They open the late histogram and the trace, while the original stream opens the model. The original stream waits for both completion events before framing in canonical order. No host read intervenes.

| Shape | Serial openings ms | Concurrent openings ms | Serial wall ms | Concurrent wall ms |
|---|---:|---:|---:|---:|
| 1 / 1 greedy | 256.942 | 124.324 | 339.118 | 206.284 |
| 244 / 151 sampled | 277.589 | 138.150 | 509.267 | 371.269 |
| 1024 / 1001 greedy, one word | 294.535 | 148.320 | 1099.637 | 953.812 |
| 1024 / 1001 greedy, split | 294.334 | 148.240 | 1094.486 | 948.482 |

[Timings](../../bench/akita-opening-chain/results/qwen3-device/run54/replay.csv) are medians of two serial and three concurrent replays per shape. Each group started a new process. All serial controls preceded the concurrent trials, so clocks, order and caching remain possible confounds. The large split case took 949.988, 948.482 and 947.206 ms including a median 0.043 ms of framing and 0.365 ms of mapped return. Its separate [setup](../../bench/akita-opening-chain/results/qwen3-device/run54/setup.csv) took 4.218 s to load and 0.128 s for graph preparation. Reserved device memory was about 59 GiB.

The [worker](../../bench/akita-opening-chain/research/qwen3-device/h100.py) checked duplicate digests and the [reader](../../bench/akita-opening-chain/results/qwen3-device/run54/verified.csv) verified every unique packet. All five matched the preceding implementation byte for byte. The large history contains 976 matching decisions out of 1001. The 151-target and one-target controls matched throughout and passed strict checking. [Six device errors](../../bench/akita-opening-chain/results/qwen3-device/run54/rejected.csv) and the following replay used the serial group. [Reader rejections](../../bench/akita-opening-chain/results/qwen3-device/run54/reader.csv) covered both wire and request mutations.
