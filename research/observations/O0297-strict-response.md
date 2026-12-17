---
id: O0297
from: [I0585, I0587, O0288, O0294, O0296, E04210, E04211, E04212, E04213, E04214]
keywords: [Qwen3-0.6B, H100, CUDA, greedy generation, response binding, independent verification, final token, once24]
---

# Two complete 1,001-token responses passed strict checking

One H100 80 GB ran four histories on the same graph with 1,024 source rows and split counters. Each encoded request occupied 4,128 bytes. The [host build](../../qwen3-proof/device/build.sh) at `31a2546f3` reproduced all eight setup pairs. The [worker](../../bench/akita-opening-chain/research/qwen3-device/h100.py) compiled the CUDA library and author afresh with CUDA 13.2 in 58.171 s. The [50 GB volume](O0289-volume-move.md) supplied the converted model and matching setup cache. The large process [loaded](../../bench/akita-opening-chain/results/qwen3-device/run59/setup.csv) in 4.062 s, including a 0.850 s read of the converted weights after three previous launches. Graph preparation took 0.099 s. The reserved device footprint after replay was 55,723,425,792 bytes.

| Supplied response | Warm replays | Median ms | Packet bytes | Matches | Strict check |
|---|---:|---:|---:|---:|---|
| Original archived | 3 | 861.244 | 18,566,477 | 976 | Rejected |
| Fresh greedy on the same prompt | 3 | 863.450 | 19,481,979 | 1,001 | Accepted |
| Greedy after 24 copies of token 1 | 3 | 861.992 | 18,490,380 | 1,001 | Accepted |
| Fresh with only the last target changed | 2 | 862.706 | 19,481,532 | 1,000 | Rejected |

[Wall times](../../bench/akita-opening-chain/results/qwen3-device/run59/replay.csv) measure transfer of both ID arrays, evaluation, proof generation and return into host-visible memory. Tokenization, rollout, setup, file I/O and independent verification are separate. [The reader](../../bench/akita-opening-chain/results/qwen3-device/run59/verified.csv) accepted all four evaluations. It checked the fresh proof in 0.614 s on this host. The top-20 public-tape control reproduced all 151 predictions in a 5,045,236-byte proof. Five shared packets matched the previous build byte for byte.

[The separate greedy rollout](../../bench/akita-opening-chain/research/qwen3-device/long.py) used the cached Metal implementation from the [short-prefix experiment](../../bench/akita-opening-chain/research/short-prefix/generate.py). Both sequences reached the declared limit. The Rust full-history evaluator and the reader of the GPU proof agreed with all predictions. On the archived public prompt the old and new continuations first diverge at zero-based position 39. Only 51 tokens at equal positions agree between the two continuations. The 976 matches above condition each prediction on the supplied old history. Neither comparison measures task quality.

[Changing the last target](../../bench/akita-opening-chain/research/qwen3-device/full.py) leaves every source row and the prediction digest unchanged. The first mismatch was at zero-based position 1000. The [reader rejected](../../bench/akita-opening-chain/results/qwen3-device/run59/strict.csv) all six crossed request and proof pairs even in evaluation mode. An [out-of-vocabulary last target](../../bench/akita-opening-chain/results/qwen3-device/run59/rejected.csv) returned no bytes. The next three valid requests reproduced earlier packets. The [independent controls](../../bench/akita-opening-chain/results/qwen3-device/run59/reader.csv) still included two acceptances and 31 rejections. These checks cover this execution and these specific mutations. The implementation remains unaudited.

[The verification kit builder](../../bench/akita-opening-chain/research/qwen3-device/release.py) takes the fresh request, public registration, first fresh packet, [receipts](../../bench/akita-opening-chain/results/qwen3-device/run59/inputs.csv), reader and an unused destination from the repository root. It includes the tracked application tree, expected pin, transport digests and a script for checking the supplied history. Keep the archive outside Git. Authenticate the input and model identity independently.
