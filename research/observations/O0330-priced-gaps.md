---
id: O0330
from: [I0001, I0613, I0621, I0622, O0029, O0036, O0312, O0316, O0319, O0322, O0326, O0327, O0328, O0329, F4241, F4242, F4246, F4247, F4248, F4249, F4250, F4251, F4252, E04448, E04449, E04452, E04454, E04455]
keywords: [Qwen3-0.6B, inference proof, H100, proof size, public advice, exact outsider, Gate gap, CUDA, verifier time]
---

# A 1,520,840-byte GPU proof for 1,001 predictions

For [the same supplied history](O0319-row-cost.md) with a 24-token prompt, Q10 once24 model, 1,024 sources, 1,001 greedy predictions and independent application vectors, the reader reports 1,001 matches and a valid boundary in all three arms. The two new steps are [signed pricing](../intents/I0621-two-tails.md) and [Gate gaps](../intents/I0622-gate-gaps.md). No inference rounding, prediction count, ranking or policy has changed. The pricing changes a short vector used in the proof. The codec changes only the wire and hash domains. It discloses exactly the sorted set to the reader.

## Matched H100 trial

Run 78 used one [H100 HBM3](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/machine.json), CUDA 13.2 and the existing 50 GB volume. In forward and reverse order discard the first two of nine replays per block and pool the remaining fourteen. For [verification](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/summary.csv) on an M3 Pro with three workers discard the first of five per block. The ranges are observed extrema.

| Vector arm | Bytes | H100 median ms | Range ms | Predictions/s | Reader median ms | Range ms |
|---|---:|---:|---:|---:|---:|---:|
| [Direction slacks](O0327-direction-slack.md) | 3,479,110 | 655.33 | 653.83–658.98 | 1,527 | 209.74 | 207.92–212.27 |
| Price both tails | 2,481,820 | 655.13 | 654.10–656.76 | 1,528 | 204.40 | 200.54–205.92 |
| Also encode gaps | 1,520,840 | 655.93 | 655.02–656.99 | 1,526 | 205.28 | 201.02–213.93 |

The [replays](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/replays.csv) include token upload, graph execution, complete device-produced proof return and a final host wait. There is no CPU proof calculation during replay. Each reserves 29,734 MiB. Compared with slacks, the combined format saves 56.29% at a median cost of 0.61 ms, within the sample spreads. The separate [phase medians](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/phases.csv) for exact products move from 0.703 to 0.821 ms and return from 0.078 to 0.038 ms. The reader spends 2.34 to 2.63 ms on row advice and 1.96 to 0.27 ms on the vocabulary. It still spends about 78 ms on weighted lookup and 35 ms on moments. The very small timing differences are descriptive.

The [64 preparations](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/setup.csv) each read 1,545,601,024 bytes at 1.231–1.785 GB/s from the mounted path. The median including repeat reads is 1.704 GB/s. The first was 1.231. Median load time is 4.101 s and vector capture takes 0.105–0.117 s. The older [19,481,675-byte control](O0319-row-cost.md) on another lease took 655.43 ms with 342 MiB less reserved. Its [optimized reader](O0322-rational-runs.md) took 429.99 ms. Overall bytes fell 92.19% across those runs. A cross-lease comparison cannot resolve small throughput changes.

## What still grows

The [lists](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/lists.csv) have 1,833 positive corrections and 11,056 exact outsiders after pricing versus 208,301 and 8,361 before. Fixed leaders remain byte identical. Every priced step and actual signed count matches [the offline predictions](O0328-gap-tails.md). The [Gate reference](O0329-gate-gaps.md) matches all 18 packed lists byte for byte. The savings in the shared prefix are 997,305 and 960,898 bytes respectively.

| Vector section | Bytes | Dependence |
|---|---:|---|
| Magic and route | 9 | Fixed |
| [Direction records](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/directions.csv) | 212,025 | 171 per source plus jumps and wide rows |
| [QKV map and corrections](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/columns.csv) | 32,723 | Count headers, selected columns and remaining corrections |
| Final short norm and error | 12,012 | 12 per prediction |
| Gate tail | 216,338 | Distinct values and adjacent gaps |
| Vocabulary | 171,507 | Steps, leaders, 149 counts, corrections and exact outsiders |
| Trace root and histogram | 262,400 | Shared fixed bytes |
| Application | 389,344 | Shape and challenge profile |
| Native openings | 224,482 | Variable |

The prefix is 907,014 bytes. The first six rows total 644,614, down from 18,605,095. Lists depend on content, policy and the padded shape. At 16 sources and three top-twenty predictions the paired evaluation shrinks from 3,635,781 to 1,350,941. At 1,024 sources and 1,024 top-twenty predictions it shrinks from 5,141,896 to 4,593,763. The latter still has 2,500,542 edit bytes and 159,344 exact outsiders. Both are mismatching evaluation controls. The separate 151-target top-twenty sample agrees with its tape and shrinks from 1,779,353 to 1,520,318. The table does not imply a universal slope or a sublinear protocol.

## Independent checks

For the same long greedy example the [other schedules](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/verified.csv) give 1,520,784 bytes, 659.41 ms and a 206.01 ms reader for the original application schedule in family j. For the shared prefix and two vector suffixes they give 2,134,728 bytes, 1,189.28 ms and a 409.13 ms reader. These use five and three retained device runs. The [offline lossless control](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/transport.csv) reduces the single vector example to 1,171,033 bytes with separate channels or 1,220,105 directly. Those sizes require host processing, excluded from device and reader timings.

Across 165 ordinary replays the independent reader checks all 54 unique arm and request pairs, plus both cross-reads of the shared family i vector format. The [111 negative decisions](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/checked.csv) include 36 strict mismatches for valid evaluations, six malformed Gate cases and eleven regenerated terminal inconsistencies. [Nineteen invalid requests](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/bad-requests.csv) produced no packet. The [observed draws](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/challenges.csv) and [depth sweep](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/prices.csv) still give a conditional peak of ten in vector mode and at most 26 in original mode. See [the work assumptions](O0312-work-factor.md). This is a research comparison. The equipment tests, finite replay set and algebraic lemmas do not establish end-to-end security, universal completeness or privacy. The [patches and commands](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md) preserve the original application.
