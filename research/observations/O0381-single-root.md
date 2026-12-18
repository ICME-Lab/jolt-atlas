---
id: O0381
from: [I0727, O0379, O0380, F3909, F3911, F3993, F3997, E05226, E05227, E05228, E05233, E05234]
keywords: [4B, H100, high coordinate, model root, single opening, histogram, signed stack, reader breakdown, trace coefficient]
---

# One signed 32-variable model opening and three verifier bottlenecks

Keep the [integer function and long inputs](O0379-four-proof.md), physical order and corrections. The four model evaluations at the same low point remain in the application argument. Bind them at two extra random coordinates drawn after the trace reduction. The CPU registration and CUDA source agreed on the one root. The regenerated catalog keeps the first eight entries and adds the two full heights considered in [the experiment](O0380-pair-four.md). The group order is late histogram, trace and model. Registration, proof domain and expected reader all change together.

On [one secure H100](../../bench/akita-opening-chain/results/qwen3-4b/run93/machine.json) the [global histogram](../../bench/akita-opening-chain/results/qwen3-4b/run93/global.log) had a median 1505.19 ms across history, space and history. The [packed histogram](../../bench/akita-opening-chain/results/qwen3-4b/run93/packed.log) measured 1486.05 ms over that sequence, or 673.6 predictions/s. All replays include input transfer and proof return. The time includes one replay immediately following preparation. The [unsplit bins](../../bench/akita-opening-chain/results/qwen3-4b/run93/single.log) took 1503.70 and 1499.05 ms. All three alternatives gave [identical proof bytes](../../bench/akita-opening-chain/results/qwen3-4b/run93/packets.sha256) per request. The opening interval was 204.52–208.49 ms with packed split bins, previously about 284 ms. The earlier proof used a separate lease. The observed allocation dropped from 69,153,587,200 to 62,688,067,584 bytes. The [paired history](../../bench/akita-opening-chain/results/qwen3-4b/run93/pair.log) took 2601.42 ms including the identical first lane. Independent [strict checks](../../bench/akita-opening-chain/results/qwen3-4b/run93/reader.log) passed on 1001, 1001 and 12 targets and the paired history.

## Where the reader works

The [phase reader](../../bench/akita-opening-chain/research/qwen3-4b/reader_phases.py) compiled the same source with timings between calls. The M3 Pro used three Rayon workers, one warmup for each input and four retained rounds per input. The [history medians](../../bench/akita-opening-chain/results/qwen3-4b/run93/reader-phases.csv) include allocations and transcript work inside the corresponding calls. The overall time also includes final cleanup.

| Work | Bytes consumed | Reader ms |
|---|---:|---:|
| Header and public data | 2287791 | 4.28 |
| Word range | 50176 | 18.28 |
| Direction prefix | 976 | 33.02 |
| Candidate screen | 752 | 4.47 |
| Lookup | 73312 | 111.45 |
| Moments | 976 | 46.30 |
| Matrix reads | 1520 | 28.55 |
| Trace product | 976 | 161.57 |
| Three native openings | 224813 | 21.11 |
| Whole proof | 2641292 | 434.94 |

The static 30-byte record for each of 73 × 1024 direction rows accounts for 2242560 bytes even in the short proof. On the trace side the verifier expands 4 × 360 rotary reads across 64 frequencies and 1024 times. These have only two shared time vectors. The attention code also expands all 1152 heads even though their triangle profiles have just four shapes plus one diagonal. These two direct costs and the public crossing tests are candidates for further reductions. Verification time and communication have different leading terms.
