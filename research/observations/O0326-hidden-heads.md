---
id: O0326
from: [I0619, O0029, O0036, O0312, O0317, O0319, O0322, O0325, F4208, F4211, F4213, F4214, F4215, F4218, F4220, F4221, F4222, F4223, E04421, E04422, E04426, E04428, E04429]
keywords: [Qwen3-0.6B, hidden divisor, QK normalization, moment sumcheck, RMSNorm, word membership, GPU proof size, H100, verifier time, CUDA Graphs]
---

# The last 688,128 public Q/K labels cost about 11 ms to remove

[Run 74](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/summary.csv) repeats the four-plane [control](O0325-selected-channels.md) on a single secure H100 80 GB HBM3 under CUDA 13.2. Both arms use the same registration, 24-token prompt, 1,024 live positions, 1,001 supplied predictions and greedy rule. All 1,001 predictions match in each full-history run. Each vector result uses one independent-vector lane. The reader uses the [cached and projective algorithms](O0322-rational-runs.md) in both arms.

| Arm | Bytes | H100 ms | Predictions/s | M3 Pro reader ms | Reserved MiB |
|---|---:|---:|---:|---:|---:|
| Four | 6,593,454 | 646.33 | 1,549 | 215.33 | 29,554 |
| Hidden | 4,529,727 | 657.00 | 1,524 | 206.35 | 29,734 |

The [GPU measurements](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/replays.csv) cover upload, device graph, complete proof return and synchronization. The host performs no proof calculation in the replay. There are two warmups followed by seven retained vectors per order, with reversed order in the second pass. The ranges are 645.36–647.45 and 654.29–658.28 ms. The 31 [preparations](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/setup.csv) include 1,545,601,024-byte reads from the 50 GB network volume at 1.539–1.726 GB/s, median 1.681 including repeated reads. Median load time is 4.116 s. The two vector graph capture times are 98.4 and 98.0 ms in four, 102.5 and 113.0 ms in hidden. Reservations include persistent and replay allocations. The live watermark is separate.

The [three-worker reader](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/reader-replays.csv) uses eight warm measurements per vector arm after registration. Ranges overlap at 213.77–220.89 and 203.83–220.20 ms. Median [reader phases](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/phases.csv) for public row parsing, range products and moments change from 8.00, 40.99 and 21.32 ms to 3.06, 23.29 and 31.55 ms. The corresponding GPU moments rise from 15.90 to 20.80 ms. The device lead phase increases from 128.44 to 130.40 ms. Proof return falls from 0.140 to 0.099 ms.

## Where the difference comes from

The [public prefix](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/verified.csv) falls from 5,980,224 to 3,915,840 bytes. Removing three bytes for each of 672 heads at each position saves exactly 2,016 bytes times the live length. The application grows from 388,800 to 389,344 bytes, the first native suffix from 224,430 to 224,543. Ten extra trace planes and seven more product pairs require 34 extra extension elements here. The 959 live range and 470 trace planes still use the padded widths 960 and 512. The 3,960 packed columns and 4,871 sparse corrections are unchanged. The [paired proof](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/summary.csv) shares this prefix. It moves from 7,206,712 to 5,143,990 bytes and from 1,164.55 to 1,179.39 ms. Its reader takes 424.12 and 415.63 ms.

Across experiments on this history the original [19,481,675-byte vector](O0319-row-cost.md) and this one differ by 14,951,948 bytes, a 76.75% reduction. The earlier H100 control took 655.43 ms. The original reader took 659.84 ms and the later [optimized reader on those same bytes](O0322-rational-runs.md) took 429.99 ms. Comparisons spanning different leases do not resolve a two-millisecond effect. For the new vector, a separate [offline encoding](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/transport.csv) reconstructs the original authenticated bytes from 1,913,451 bytes. It still includes the visible direction records. This compressor was outside both timed paths.

## What the checks cover

The [device integer code on the host](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/endpoints.csv) reproduced the earlier 180,416 occupied intervals at both ends of every reachable root cell, including 447 direct roots. The test covered 16,776,896 roots, 503,306,880 word tests and 67,107,584 signed division boundaries under undefined behavior checks. The [18 earlier examples](O0317-row-return.md) never took the direct branch. Those synthetic endpoints do not establish that whole requests exercise that branch.

Of 85 ordinary replays, the [14 distinct packets](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/checked.csv) all passed independent verification with their expected reports. Short, ragged, full, dense, direct projection, repeated schedule, histogram and top-twenty cases are included. Evaluation of a mismatching answer is separate from its strict rejection. All 41 negative checks failed as intended. These include 11 independently [regenerated inconsistencies](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/inconsistent.csv) in A, C, b, q, v, s, the alias, virtual words, the first off-head cell and the rotary guard. Seven malformed requests [returned no proof](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/bad-requests.csv).

Every [draw schedule](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/challenges.csv) matched. The vector uses 5,927 draws with 20,765 elements and 7,787 counted application calls. For all [56 depth pairs per interface](../../bench/akita-opening-chain/results/qwen3-row-cost/run74/prices.csv) the conditional peak remains 10 in vector mode and at most 26 in the original mode. The [work-factor calculation](O0312-work-factor.md) has unresolved extraction, binding, integer and hash assumptions. The algebra and negative checks cover only part of the end-to-end security argument. The [recipe](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md) uses experimental domains.
