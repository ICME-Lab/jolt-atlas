---
id: O0386
from: [I0733, O0383, O0384, O0385, E05252, E05253, E05255, E05256, E05258, E05259, E05261]
keywords: [grouped opening, precommitted group, three commitments, Akita, proof size, verifier, GPU prover, Qwen3-4B-Instruct-2507]
---

# Three signed tables fit one 80463-byte native frame

Use the same trusted registration, inference and public requests as [O0383](O0383-private-band.md). The three producer profiles of [the chosen order](../../bench/akita-opening-chain/results/qwen3-4b/grouped/guided.csv) are identical to their pinned signed singleton profiles. The [unrestricted planner](../../bench/akita-opening-chain/results/qwen3-4b/grouped/catalog.csv) selects a lifted evaluation trace that the GPU adapter rejects. The public adapted schedule uses the model singleton as guide. Its three opening points have 26, 30 and 32 coordinates. The common setup contains 8388608 field elements. The other two individual matrices are prefixes. The D columns follow witness offsets in order 32, 26, 30. Digest, point and opening order is 26, 30, 32. Use a new transcript domain for the single shared session binding.

## Measured tradeoff

[H100 run 98](../../bench/akita-opening-chain/results/qwen3-4b/run98/packed.log) includes the fused reduction of O0385. Three whole history replays in slots 0, 2 and 4 give a median of 1341.357 ms for 1001 predictions (746.26/s). The single native opening takes about 212 ms. Device allocation above initial use is 60259565568 bytes. The earlier fused version measured about 1337 ms total, 207 ms for three overlapping openings and 62688067584 bytes. These separate leases give no evidence of a prover speedup.

The [reader](../../bench/akita-opening-chain/results/qwen3-4b/run98/reader-phases.csv) uses the O0384 method, three workers on an M3 Pro, excluding registration. Medians follow one warmup per request and four measured checks. Each frame includes its four-byte length.

| Request | Complete bytes | Native bytes | Reader ms | Native ms |
|---|---:|---:|---:|---:|
| History | 265632 | 80463 | 19.861 | 11.806 |
| Space | 266601 | 80340 | 19.538 | 11.677 |
| Sum | 214161 | 80402 | 19.107 | 11.653 |

History previously took 409796 bytes and 27.371 ms. Its 55137 public bytes and 8127 extension elements retain their sizes. The [two-lane version](../../bench/akita-opening-chain/results/qwen3-4b/run98/pair.log) has 476046 bytes and took 2317.800 ms once. The 1001-prediction sampling report uses 1031813 bytes with its additional public candidates. These measurements keep the 1024-slot capacity, including for short requests.

The [application controls](../../bench/akita-opening-chain/results/qwen3-4b/run98/reader.log) cover distinct schedules, paired domains, reporting, mismatch and stopping rules. With a valid history, [isolated changes](../../bench/akita-opening-chain/results/qwen3-4b/run98/native.log) to each of the three roots, points and scalar values, to the common binding and to a native proof byte all failed. The verifier uses the original Akita library. The checks cover implementation behavior and do not establish an end-to-end soundness level.
