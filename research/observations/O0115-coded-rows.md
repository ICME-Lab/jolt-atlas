---
id: O0115
from: [I0273, F1816, F1817, F1819, F1821, F1824, O0087, E02227, E02230]
keywords: [model projection, signed alphabet, systematic interpolation, Akita, sampled row, inner image, public preprocessing, Qwen3, Maverick]
---

# Coded model reads shrink the final witness at a cost in public data

The [integer and catalog screen](../../bench/akita-opening-chain/research/coded-rows/screen.py) uses the [pinned Akita checkout](../../bench/akita-opening-chain/research/single-root/README.md), the [Maverick row pieces](../../bench/akita-opening-chain/results/single-root/pieces.csv) and the [Q10 gate shapes](../../bench/akita-opening-chain/research/qwen-fold/gate.py). This concerns two FFN contractions only. For gate and up the output width is 16384 or 6144. For down it is 5120 or 1024. In the first workload the selected matrices cover all 24 routed layers and all 128 experts. In the second they cover 28 dense layers. Treat Qwen as a dimension control with the same two-word parity option. Its deployed source representation and proof schedule differ.

## Distance and entries

Use as many parity rows as systematic rows, with 128 equal buckets on each side for the small alphabets. Take one independent draw per bucket. The reference uses systematic polynomial interpolation through n distinct prime-field nodes at n further distinct nodes and 64 buckets on each side. The difference polynomial of degree below n has at most n−1 roots even for extension-valued coefficients. Each reference parity value uses four signed offset words to represent a prime-field element. Systematic entries use one 16-bit word throughout.

[The comparisons](../../bench/akita-opening-chain/results/coded-rows/comparison.csv) charge b from the exact binomial bound at a setup target of 144 bits. F1817 is tested at 128 bits per query vector before rounding the displayed logarithms. The tighter column balances the integer zeros across buckets. Both bounds condition on a correct fixed registration and a fixed false vector after setup. These are local tests only.

| Routed model | Setup loss bits, gate / down | Sampling bits, gate / down | Selected GB | Full extra parity GB | Selected products by direct regeneration |
|---|---:|---:|---:|---:|---:|
| 64 symbols | 146.85 / 148.09 | 156.00 / 155.29 | 31.407 | 1546.188 | 49,478,023,249,920 small integer |
| 512 symbols | 153.58 / 144.81 | 183.90 / 183.41 | 31.407 | 1546.188 | 49,478,023,249,920 wider integer |
| Interpolation | deterministic | 128.01 / 128.04 | 26.172 | 3092.376 | 24,739,011,624,960 field |

Full direct parity generation uses 4,881,831,627,325,440 terms at either width. Faster interpolation algorithms may change this cost. The routed part of the original model would use 773.094 GB as uncompressed signed words. Its actual compressed source remains necessary. The 64-symbol choice selects 2.34% of the gate/up and 7.50% of the down word counts. On the Q10 dimensions the corresponding fractions are 6.25% and 37.50%, with 22,020,096 and 66,060,288 selected bytes. [Other rates](../../bench/akita-opening-chain/results/coded-rows/rates.csv) use the least admissible equal-bucket count with an integer bucket size at three fixed expansion factors. No global optimum follows.

## The public image is a separate resource

The [catalogs](../../bench/akita-opening-chain/results/coded-rows/plans.csv) passed the pinned planner and catalog reader. At 117 polynomials of size 2²⁷ the small code uses one signed digit per entry. The 198,612,096 initial witness entries are joined by 176,552,320 in a separate ordinary group and 714,112 for a single projected Y. This totals 375,878,528 versus 907,175,040 on the existing root. Estimated payload across these three proofs is 234,119 bytes versus 83,268. That excludes all terminal, registration and application material. In the per-layer alternative 24 grouped U commitments cost 16,771,072 initial entries and an estimated 79,111 payload bytes in place of the Y group.

Place one contiguous segment per family, digit, sampled row and layer in a layout with columns changing fastest. Count one full inner image for every nonempty intersection of a selection slot and an Akita block. Blocks have power-of-two lengths. If length a and slot width b both divide the segment length, each period of lcm(a,b) has lcm(a,b)/a + lcm(a,b)/b − 1 intersections. A global slot spans all 24 layers. [This representation](../../bench/akita-opening-chain/results/coded-rows/cuts.csv) requires 2,013,265,920 fixed bytes to choose 24,379,392 inner image bytes globally. Allowing independent choices in each layer costs 25,971,130,368 fixed and 306,708,480 selected bytes. These are logical public reads, not inherently packet bytes. An alternative can use smaller blocks and precomputed outer contributions. At 2¹⁸ the 131072-word blocks fit even a local row, but it takes five digits and 3,377,832,064 initial witness entries.

The screen tests the scheduling and number of intersections. It does not generate encoded weights, carry out the matrix proof or measure register, memory or time behavior on a GPU. The split layout requires authentic public partial inner images, adding them before outer decomposition, adequate setup parameters and client access to the index. The first model contractions of I0253 are unchanged. A full comparison should include a cheaper public pin or a different ordering before building selected-row kernels.
