---
id: O0122
from: [I0053, I0265, I0305, I0306, I0307, I0308, I0309, F2155, F2165, F2171, F2176, F2177, O0113, O0121, E02468, E02469, E02470, E02471]
keywords: [fixed weight rank, Q10, shared digit shift, practical bound, Akita inner basis, registered images, vocabulary, signed coefficients]
---

# Little room remains within the fixed shift coding, while its registration cost varies widely

The [rank and allocation check](../../bench/akita-opening-chain/research/shift-columns/README.md) used the full Q10 vocabulary and the 196 ordered body matrices of [I0053](../intents/I0053-weight-digits.md). The field input uses two separate components. Lengths below are per component. The known head input is one bounded integer vector. The [large-gap witness](O0121-head-images.md) gave a [matching score digest](../../bench/akita-opening-chain/results/shift-columns/replay.csv) on all 151936 rows with eight radix-11 coefficients. Their observed range was −1962 through 2682.

## Before padding

The [rank test](../../bench/akita-opening-chain/results/shift-columns/bounds.csv) fixes groups of 128 rows for the known head and 32 for the field cases. It certifies nonzero minors over the rationals. Use the sum of the per-group bounds under separate linear readout of these groups. Actual lengths use the specified signed units and copies. The last column minimizes just this count over [eleven tested radices](../../bench/akita-opening-chain/results/shift-columns/census.csv), which can change the ranks and the grouping.

| Panel | Radix | Input digits | Rank floor | Ideal ignoring mass | With mass | Best count and radix |
|---|---:|---:|---:|---:|---:|---|
| Known head | 11 | 6 | 1207001 | 1215482 | 1215482 | 1215482 at 11 |
| Field head | 11 | 19 | 3180645 | 3190650 | 3190650 | 3190650 at 11 |
| QKV | 11 | 19 | 2399982 | 2400108 | 2400108 | 2400108 at 11 |
| O | 5 | 28 | 887687 | 887692 | 887692 | 717735 at 7 |
| Gate and up | 11 | 19 | 3611542 | 3611583 | 3611799 | 3611799 at 11 |
| Down | 5 | 28 | 888853 | 888875 | 888875 | 888875 at 5 |

The gate and up group had 12 rows above 6553 units among 172032. Four were on layer 2, two on 26 and six on 27 with zero-based indexing. Each needed two copies and the optimal allocation cost 216 extra positions in total. Giving every row a second complete copy would change the physical conclusion dramatically. For O, changing the coding helps far more than closing the five-position gap at radix 5. The rank lower bounds describe the chosen spans. Neither a full-rank claim over the proof field nor a lower bound on all other encodings follows.

## After selecting an inner basis

The [13 distinct catalog requests](../../bench/akita-opening-chain/results/shift-columns/catalog.csv) all selected one 16-bit inner digit and passed the policy round trip. For the regular comparison use one maximum copy count per family. In each body row below choose the joined layout, which had the smaller image estimate. Allow distinct actions by layer. Input components and clients at identical positions can use the same base images.

| Case | Original i16 matrix in B | Padded signed product in B | Dense base images in B | All output images in B |
|---|---:|---:|---:|---:|
| Known Q10 head, 1 | 311164928 | 4194304 | 167772160 | 262144 |
| Known Q10 head, 24 | 311164928 | 100663296 | 50331648 | 1572864 |
| Field Q10 head | 311164928 | 33554432 | 318767104 | 1048576 |
| QKV | 234881024 | 16777216 | 469762048 | 524288 |
| O | 117440512 | 4194304 | 939524096 | 262144 |
| Gate and up | 352321536 | 67108864 | 939524096 | 1048576 |
| Down | 176160768 | 4194304 | 1409286144 | 262144 |
| Known Maverick head, 1 | 2068971520 | 33554432 | 4362076160 | 1048576 |
| Known Maverick head, 24 | 2068971520 | 805306368 | 2055208960 | 11010048 |
| One expert gate and up | 167772160 | 14680064 | 1174405120 | 458752 |
| One expert down | 83886080 | 11534336 | 2214592512 | 540672 |

The Maverick rows use the signed envelope. [Aggregated weight moments](../../bench/akita-opening-chain/results/shift-columns/moment.csv) give additional logical bounds only. For example with the head at radix five a uniform four copies per row gives 808192 copies. The magnitude bound from the first moment gives at most 644618 across the matrix. It cannot identify which rows or positions can be shared.

The physical catalogs can change the block width and ring dimension. They are distinct from the illustrative rank groups. A small signed output can coexist with expensive registered images. The study omits all proof costs of authenticating those images and the schedule of obtaining and using the public inputs. The numbers do not predict joint runtime, communication, registration reuse or a protocol security level.
