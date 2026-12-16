---
id: O0240
from: [I0468, I0472, I0473, I0475, I0496, I0514, I0527, F3257, F3544, F3545, F3546, F3547, F3548, F3549, O0188, E03707, E03723, E03724]
keywords: [Akita, balanced digits, weak product, tuple keys, source reach, radix lift, carrier degree, schedule estimate]
---

# Two short planes cost about one full plane at the largest tested height

Plan isolated commitments on 84 columns of 2ⁿ values, with a balanced source of width 8, 6 or 4 bits. Compare one balanced 16-bit source per two, three or four entries respectively, and a 16-bit source over the original width. For three use widths 5,5,6 under the same six-bit contract. Keep the non-chunked opening policy and search opening basis log 3. Each artifact reloaded under the intended contract. All 21 balanced decompositions include the intended intervals.

| n | Short bits | Tuple | Short total | Packed total | Short setup | Packed setup |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 8 | 2 | 6984320 | 4768384 | 1419264 | 709632 |
| 16 | 6 | 3 | 6766976 | 4055424 | 1419264 | 473088 |
| 16 | 4 | 4 | 6766976 | 3030272 | 1419264 | 354816 |
| 18 | 8 | 2 | 8505472 | 6983296 | 1419264 | 946176 |
| 18 | 6 | 3 | 8505472 | 5977984 | 1419264 | 630784 |
| 18 | 4 | 4 | 7874176 | 5109120 | 1419264 | 473088 |
| 20 | 8 | 2 | 11718912 | 11740928 | 1892352 | 946176 |
| 20 | 6 | 3 | 11215872 | 9492096 | 1892352 | 630784 |
| 20 | 4 | 4 | 10116608 | 8709248 | 1892352 | 524288 |

Total counts the root and recursive output witness lengths. Setup counts estimated field elements. The 2²⁰ pair has 7950208 and 7972224 root outputs and the same 78728 estimated payload bytes. Its 16-bit full-width control has 15357440 total and 78994 estimated bytes. Packing may require [returning components](../intents/I0514-packed-feedback.md) for downstream arithmetic, a separate cost from the commitment.

The [radix check](../intents/I0527-weak-pairs.md) uses the measured response diameter, source recomposition, multiplier mass and maximum matched magnitude. With one common multiplier the bounds B for byte pairs range from 270079 to 1089247, for triples from 34751 to 300919 and for quadruples from 33263 to 37351. These pass at 2³², 2²⁰ and 2¹⁶ respectively. Crossing all independent multipliers still admits all byte profiles. For three or four, this sufficient bound fails even at the smallest integer radix B′+1. No impossibility follows.

At n=20 the short roots have four, four and eight stationary residues per word respectively. At n=16,18 they have only two. For three or four planes require an additional alignment argument in the smaller profiles. For all heights the actual application must ensure complete words, the assumed common multiplier when used and dictionary membership. The calculation omits other groups, terminal work, lookup cost, message framing and actual time. See [method](../../bench/akita-opening-chain/research/weak-pairs/README.md), [prices](../../bench/akita-opening-chain/results/weak-pairs/prices.csv), [root parameters](../../bench/akita-opening-chain/results/weak-pairs/profiles.csv) and [room checks](../../bench/akita-opening-chain/results/weak-pairs/room.csv).
