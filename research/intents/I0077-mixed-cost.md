---
id: I0077
from: [I0005, I0013, I0029, I0030, I0062, I0066, I0069, I0071, I0073, I0074, I0076]
keywords: [Akita, Qwen3, successor witness, digit layout, sumcheck degree, setup size]
---

# How much does changing the meaning of digits affect the successor witness across 28 Akita layers?

The comparison used the [Qwen3 v16 configuration for 1,024 tokens](../../bench/akita-opening-chain/results/qwen3-v16-schedule-1024.akita). It includes weights, inputs, outputs and data carried over from the preceding stage. We varied only the digit layout and checked the roots of all 28 layers and the 27 connections. We serialized and reloaded each candidate configuration and confirmed that every distinct row matched its original configuration. Regenerating the baseline produced SHA-256 7d595cf1876259d74233dd063c0b7a2c1e7617951825250df6c84ab0139bc314, matching the saved version.

Join [all 420 records](../../bench/akita-opening-chain/results/qwen3-bit-schedule.csv) to the [breakdown by group](../../bench/akita-opening-chain/results/qwen3-bit-layout.csv) on mode and carry_coeffs. Source width 0 denotes one-hot, 1 a negative bit, 2 a ±1 value, 3 two coefficients and 4 a single numerical digit. Each group used one polynomial, one chunk and ring degree 1,024.

## Comparison at the same maximum row count

| Design | Total coefficients passed on at layer 28 | Total over 28 passes | Setup elements at layer 28 | Elements sent for selection checks |
|---|---:|---:|---:|---:|
| original | 301,314,048 | 8,423,950,336 | 78,127,104 | 1,496 |
| tight_hot | 277,450,752 | 7,767,031,808 | 143,354,112 | 1,481 |
| bit25 | 166,883,328 | 4,663,748,608 | 26,492,928 | 1,400 |
| pair25 | 126,652,416 | 3,538,468,864 | 21,643,776 | 2,554 |
| raw25 | 102,057,984 | 2,850,471,936 | 21,255,168 | 4,319 |

All designs allow at most 2²⁵ rows. original uses 17 tables with 16 choices each. tight_hot uses 16 such tables plus a final 16-way table with 2²⁰ rows. bit25 uses 15 tables with [four cells per numerical value](I0073-bit-cells.md) and two 16-way lookup tables. pair25 assumes every check uses [two coefficients](I0071-pair-grid.md), while raw25 assumes [one digit and two intermediate values](I0069-half-tree.md). Both pack the tail tightly. We have yet to run reconstruction, reads and the checks themselves across all layers for each design.

The last column counts extension field elements for sumcheck and terminal values, excluding shared procedures such as summing root values. For n row bits and l selection bits, one-hot and bit encodings require 3(n+l)+1, two coefficients require 6n+2 and one digit requires 10n+7 per interval. Even with the same number of rows, two coefficients require a higher degree, and one digit requires generating and rescanning intermediate tables. Using one digit throughout minimizes the successor witness, but may exceed the same working memory budget.

## Where the savings come from

We used the [length formulas](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/witness.rs#L1020-L1052) to compare just the selection tables at layer 28. P counts positions, B counts blocks, s is the subring degree and L counts response digits. Here the inner rank is 1, the outer and partial evaluation digit counts are 22 and the extension degree is 2.

| Digit breakdown | original | bit25 |
|---|---:|---:|
| Response Z = 1,024 P L | 142,606,336 | 75,497,472 |
| Inner image T = 1,024 B × 22 | 98,041,856 | 51,904,512 |
| Partial evaluation E = 2s B × 22 | 24,510,464 | 7,208,960 |

The numerical tables in bit25 use P = 1,024, B = 128, s = 64 and L = 4. This excludes the change to halved signed responses. We cannot assume the same challenge parameters at every layer. For example, the large tables in tight_hot start with s = 128 and L = 4, then switch to s = 256 and L = 3 partway through. Setup grew even with the tail packed tightly.

Packing the 3,760,201,728 coefficients saved over 28 passes at exactly 3 bits each would save about 2.63 GiB of traffic for one write and one read of each coefficient. If the implementation already fuses those operations, that traffic is already absent. At 3 bits per coefficient, layer 28 alone goes from 107.76 MiB to 59.68 MiB. Actual storage depends on alignment, double buffering, which values coexist and the opening procedure. These figures do not measure overall peak memory.

## Comparison with larger tables

At layer 28, bit26 has 136,484,864 coefficients, bit27 has 118,194,176 and bit27pad has 115,496,960. bit27pad uses four tables of 2²⁷ rows for numerical values and leaves addresses unchanged. At 32 bytes per pair, the two sets of Pair arrays alone in the original [CUDA row buffers](../../cuda/qwen/selector.cu) take 384 MiB for 2²⁵ rows and 1,536 MiB for 2²⁷ rows. Keeping the same memory footprint for the larger case requires splitting into intervals, rescanning or fusing the first stage. Both pair28 and raw29 have B = 512, so the partial sum argument assuming at most 256 blocks no longer applies.

In an [earlier 128-token GPU test](../../bench/runs/qwen-norm-and-akita-width-b300.csv), reciprocal had median times of about 351 ms overall, 135 ms for commitment and Akita opening and 83 ms for digit evaluation and Shout. We do not extrapolate these to 1,024 tokens. The most promising order is to try bit25 first because it preserves both row count and degree, then try larger tables within the same working memory budget. The criterion is whether time saved on commitments and openings exceeds the combined increase in generation, conversion, reads, rescans and extra synchronization.

## Reproducing the configuration

The [connection procedure](../../bench/akita-opening-chain/src/segment/schedule.rs) carries forward setup references and the next witness from the preceding stage. We enabled the public release’s default proof of work. Standalone digit tables cap the logarithm of the opening radix at 3. Signed tables use the BalancedSignedDigit contract matching their actual width. The previous root guides the group search, starting with the first v16 root on the first pass. The opening cap is 4, the internal cap is 10 and the successor ring degree is 64. Candidates for A are powers of two from 64 to 2,048, B takes 64 and 128, and D is 64. We used the guided planner with continuation cost reoptimization disabled and ran the standard checks on each resulting row. estimated_payload_bytes estimates the cost of closing from that root and cannot be summed to obtain a proof length for 28 layers.
