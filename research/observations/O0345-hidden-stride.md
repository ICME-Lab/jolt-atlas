---
id: O0345
from: [I0001, I0636, O0029, O0036, O0312, O0342, O0343, F4330, F4331, F4332, F4333, F4334, F4335, F4336, F4337, F4338, F4339, F4340, E04555, E04556, E04557, E04560, E04566, E04567, E04568]
keywords: [Qwen3-0.6B, normalization, first crossing, hidden stride, H100, sparse fallback, GPU proof, sumcheck, reader]
---

# Regular direction certificates remove 143579 bytes at full length

[Run 83](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/summary.csv) compares [family n](O0342-merged-words.md) and the [hidden stride](../intents/I0636-hidden-stride.md) in family o. Use the same 24-token prompt, all 1001 required greedy predictions and the same boundary, Q10 once24 arithmetic, trusted registration and three Akita sources. The original, vector and paired profiles have distinct challenge schedules or lane counts. Compare within a profile.

| Profile | Family | Bytes | H100 median ms | Predictions/s | Reader median ms |
|---|---|---:|---:|---:|---:|
| Vector | n | 980455 | 671.49 | 1490.7 | 207.10 |
| Vector | o | 836876 | 672.96 | 1487.5 | 211.91 |
| Original | n | 980553 | 669.33 | 1495.5 | 205.48 |
| Original | o | 837153 | 670.96 | 1491.9 | 212.12 |
| Pair | n | 1611132 | 1207.32 | 829.1 | 414.08 |
| Pair | o | 1468120 | 1210.57 | 826.9 | 424.34 |

## What changed

Each regular direction row sends its interval label. Two spare words constrain the stride within it. Two spare products handle this constraint and the conservative slack on the same trace. After the matrix reduction one 64-stage product covers both uses of the stride. A short bound may fail on either side. Such rows retain the exact certificate. High digits above the low 16 bits use only their actual planes. See the [algebra](../Akita/HiddenStride.lean), [staged implementation](../../bench/akita-opening-chain/research/qwen3-row-cost/stride.patch) and [earlier forecast](O0343-hidden-stride.md).

For the full vector [both direction sections](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/stride-layout.csv) reconstruct from the old full moments. Exactly 58256 rows use one byte, 74 miss a conservative bound and 38 otherwise require explicit handling. Two bytes per hidden row save 116512 bytes. Packing high planes saves another 27648. The directory drops from 212025 to 67865. The shared prefix falls from 349884 to 205724 bytes. The added product costs 560 bytes per lane and the native opening grows 21 bytes on this vector. The remaining packet consists of 406672 application and 224480 native bytes. [Offline Zstandard](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/transport.csv) on the raw vector gives 762084 bytes. It is outside production proving and verification.

The paired 151-target ordered example drops from 1074654 to 1019979 bytes and the 1024-target ordered example from 2177458 to 2043298. On a constant history the two changes together save 574863 bytes including both lanes. The one-position example saves 18680 bytes, mostly from high digits. These inputs all use the same exceptions as the offline reconstruction.

## Measured costs

The [H100 80 GB HBM3](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/machine.json) used CUDA 13.2 and driver 595.112.07. The GPU handles the token input, inference, trace, proof, Fiat–Shamir draws and packet. [Warm time](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/replays.csv) includes transfer in both directions. Exclude preparation, capture, file I/O and independent checks. Discard the first two replays of each block. Use reversed vector orders with 14 retained per arm, five for original and three for paired. The vector ranges overlap at 668.35–673.95 and 670.31–674.87 ms. The median difference of 1.47 ms is small relative to the block variation. Both reserve 31488737280 bytes. The measured arena high-water mark grows by 1982464 bytes. The 69 [volume reads](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/setup.csv) of 1545601024 bytes have a 1.617 GB/s median. Median load time is 4.21 seconds.

The [independent M3 Pro reader](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/reader-replays.csv) uses three workers after registration, with eight retained times per arm on vectors and four on each other profile. The vector trace reduction changes from 39.53 to 41.02 ms on device and from 25.99 to 30.26 ms in the reader. The reader moment phase changes from 35.54 to 37.12. See [phase distributions](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/phases.csv).

## Checks and limits

All [36 distinct packets](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/verified.csv) at seven heights match the reference predictions and reports. The n digests match the earlier lease. Alternative direct forms, dense moments and retained or separate product paths agree with the corresponding packets. The device rejects 13 invalid requests. The [180 negative checks](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/checked.csv) include 30 inconsistencies recomputed on the device. A changed complement, balanced change of index, nonzero explicit index, false product or endpoint, changed packed bit and wrong channel contraction each fail at a sumcheck terminal.

The [vector schedule](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/challenges.csv) has 6209 draws, 6004 groups, 21229 elements and 8091 counted calls. Assign two units per new round and one to the final independent pair. The [conditional full-height sum](../../bench/akita-opening-chain/results/qwen3-row-cost/run83/prices.csv) moves from 113.92695 to 113.92419 bits. Peak charge remains ten. The [owner and opening assumptions](O0312-work-factor.md) remain unresolved. Neither the tests nor this application accounting certify end-to-end security. The proof also discloses the label and exceptions. See [the reproduction commands](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md) and [standalone kit](../../bench/akita-opening-chain/research/qwen3-row-cost/stride.md).
