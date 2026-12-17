---
id: O0340
from: [I0220, I0616, I0622, I0626, I0630, I0631, O0312, O0322, O0334, O0338, F4287, F4288, F4289, F4290, F4291, F4292, F4293, F4294, F4295, F4296, F4297, F4298, F4299, F4300, F4301, F4302, E04505, E04507, E04511, E04519, E04520, E04521, E04522, E04523]
keywords: [Qwen3-0.6B, H100, Gate cover, lookup dictionary, public fractions, zero weight, verifier, communication, CUDA Graphs, signed tails]
---

# A larger Gate dictionary shortens the packet and a second tree saves verifier time

[Run 80](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/summary.csv) compares three programs in one H100 80 GB HBM3 session. Keep the Q10 once24 model, the 24-token prompt, all 1,001 supplied response tokens and the stop check. Family k uses [exact Gate gaps and committed counts](O0334-count-planes.md). Family l uses the [aligned cover](O0338-gate-cover.md). Family m keeps that cover and adds a [public fraction tree](../intents/I0631-public-fractions.md) per lane. The direct reader and the public tree yield the same inference claim in different protocol domains.

| Schedule | Family | Raw B | H100 median ms | Predictions/s | Reader median ms |
|---|---|---:|---:|---:|---:|
| Vectors | k | 1,270,814 | 661.86 | 1,512.4 | 206.45 |
| Vectors | l | 1,115,704 | 659.21 | 1,518.5 | 208.54 |
| Vectors | m | 1,130,550 | 666.55 | 1,501.8 | 177.74 |
| Original | k | 1,270,687 | 658.99 | 1,519.0 | 206.35 |
| Original | l | 1,115,769 | 659.31 | 1,518.3 | 208.02 |
| Original | m | 1,130,419 | 666.82 | 1,501.2 | 177.90 |
| Pair | k | 1,896,470 | 1,188.82 | 842.0 | 409.78 |
| Pair | l | 1,741,702 | 1,188.57 | 842.2 | 419.61 |
| Pair | m | 1,771,341 | 1,203.88 | 831.5 | 352.86 |

## What was timed

[Warm device replays](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/replays.csv) include token tape transfer, graph launches, fixed inference, commitment, Fiat–Shamir, all three Akita openings, packing, return and the completion wait. The CPU supplies the tape and starts and waits for graphs. No proof arithmetic is on the host. Exclude preparation, capture, file writes and verification. For vectors take 14 samples per arm after discarding two from each block, reversing order in the second block. Original and pair use five and three warm samples. The vector ranges are 658.77–664.08, 658.47–662.56 and 665.72–670.56 ms. The order of k and l reverses between sweeps. Do not infer a throughput gain for l, or 1,500 predictions/s on every m replay.

The [separate macOS reader](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/reader-replays.csv) uses an M3 Pro with three workers and an already loaded registration. Each vector has eight timed reads after dropping one in each order. There are four per other schedule. One m vector read took 229.22 ms. The [weighted lookup phase](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/phases.csv) has reader medians 79.68, 83.53 and 51.37 ms. GPU lookup medians are 187.88, 187.50 and 194.95 ms. Relative to l, m costs 7.34 ms and 14,846 bytes on this vector, saving 30.80 ms of median verification. These independent times do not describe a networked end-to-end measurement.

[CUDA 13.2 and driver 595.112.07](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/machine.json) used the cached plans on the retained 50 GB volume in US-CA-2. The [73 preparations](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/setup.csv) read 1,545,601,024 weight bytes each at 1.155–1.702 GB/s, median 1.606, with median load 4.232 s. This includes repeated reads. Capture took 0.106–0.126 s for the six vector blocks. Peak replay reservations were 31,218,204,672 bytes for k and l and 31,220,301,824 for m. The long arena watermark stayed at 14,281,596,416 bytes.

## Size accounting

For [the long vector](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/cover-layout.csv) take core 2²¹, exponent four and 128,345 occupied blocks. They replace 294,308 transmitted keys and introduce 1,759,212 unused legal slots. Live dictionary size grows from 4,619,684 to 6,378,896, still below 25·2¹⁸. The Gate section drops from 216,338 to 61,475 bytes. The l packet has 490,007 shared bytes, 401,312 application bytes and 224,385 native bytes. The m packet has the same prefix, 416,096 application bytes and 224,447 native bytes. Paired packets pay the prefix once. The 151-target ordered-twenty sample gives 1,282,093, 1,239,531 and 1,269,032 bytes respectively. This sample has only two replays. The m packet is larger than k on three of the eighteen cases, including the one-token example.

Compared with [the original 19,481,675-byte vector](O0319-row-cost.md), l is 94.27% smaller. That comparison spans leases. The new prefix still has 212,025 bytes of direction data, other row fields and a 171,507-byte vocabulary section. Long inputs and uncertain rankings can still increase its size. [Offline split compression](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/transport.csv) reconstructs the l and m vectors exactly from 949,705 and 964,551 bytes. This is optional host transport over trusted local samples. It is outside the timed CUDA proof.

## Checks and assumptions

The [independent checks](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/checked.csv) accepted 54 packets and rejected 142 negatives. Each family uses all seven padded heights. All k digests match run 79. All reports, predictions, covers, phase lengths, negative policies and native byte adjustments reconciled. The device returned no proof on 19 malformed requests. Separate fault builds generated 20 complete inconsistent packets with recomputed challenges. The four new cases failed on live key, live weight, public projection and inactive key. In the third case the changed public value multiplies a zero histogram entry. The original dot product alone could not detect it.

All [challenge frames](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/challenges.csv) agree with the symbolic counts. Every advertised live key, even one with zero weight, is included in the pole checks. The extra padding key zero already occurs in the dense core. The old support cap still counts all 25·2¹⁸ dictionary slots. The new tree assumes 25 fixed claims before its projection and checks both terminal reads, including the truncated last block. It adds 324 draws, 348 challenge elements, 301 incoming groups and 328 modeled steps per lane. The conditional sum adds 876 units. The [ideal application price](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/prices.csv) at the largest vector remains 10 units for the largest group. Summing groups changes 113.93517 bits to 113.86325. Neither calculation supplies the [missing native and composition assumptions](O0312-work-factor.md) or a security level for the complete system.

[Reproduction](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md) includes both [direct](../../bench/akita-opening-chain/research/qwen3-row-cost/gate.md) and [tree](../../bench/akita-opening-chain/research/qwen3-row-cost/tree.md) kits with matching readers. Their manifests are [gate.sha256](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/gate.sha256) and [tree.sha256](../../bench/akita-opening-chain/results/qwen3-row-cost/run80/tree.sha256).
