---
id: O0216
from: [I0147, I0161, I0192, I0491, I0492, I0500, I0503, I0504, F0946, F3337, F3338, F3404, F3405, F3406, F3407, F3408, F3409, O0203, O0204, O0211, E03561, E03562, E03563, E03565, E03572, E03573, E03577, E03579]
keywords: [Q10, binary projection, disjoint lanes, loose bound, signed integers, bucket accumulation, matrix transpose, operation count]
---

# One dense support family covered ten Q10 histories with fewer additions

For each [earlier Q10 request](O0203-short-rectangle.md), combine both X and Y low words of all 57 stages in a single projection. Reproduce each plane's energy, size and high count before using it. Retain the same high directory. For m contiguous channels at a time, take an independent sign and a 128-bit support in the ideal experiment. The [replay](../../bench/akita-opening-chain/research/block-filter/README.md) uses deterministic test seeds. The [two-response proof](../intents/I0504-block-filter.md) allows K=62947326, giving the same 125894652 bound on each source as the earlier four-response comparison. Divide the support into balanced chunks minimizing the addition count with at most 16 MiB of integer bucket scratch per chunk.

Each of m=64,128,256 passed the single draw on all ten requests, 987820032 entries per width. The stricter |y|<2²³ passed on only two per width. All 34 [response calculations](../../bench/akita-opening-chain/results/block-filter/projections.csv) agreed with a separate transposed calculation modulo 2⁶⁴−59. Every width tested on p1001 is shown below. This request has 1024 inputs and 119537664 signed entries. The transpose counts additions to make the source row weights, excluding their application.

| Lanes | Chunks | Additions per site | Weight additions | Response bytes | Largest absolute entry |
|---:|---:|---:|---:|---:|---:|
| 16 | 8 | 8.140 | 60293112 | 8192 | 24419316 |
| 32 | 8 | 8.281 | 30408696 | 16384 | 16738448 |
| 64 | 9 | 9.193 | 16990199 | 32768 | 15015778 |
| 128 | 10 | 10.158 | 9412598 | 65536 | 11600608 |
| 256 | 10 | 10.315 | 4743158 | 131072 | 12852318 |
| 512 | 11 | 11.315 | 2605045 | 262144 | 9047735 |
| 1024 | 12 | 12.350 | 1421300 | 524288 | 10010498 |

At m=128 the signed addition count is 1214232064 and the answer has 16384 four-byte entries. The previous 2048×384 rectangle charged 4647026688 additions and 1108536 bytes in 114 separate lists. Word generation, noncontiguous access, later reductions and opening are distinct costs. A narrower reply increases the number of row labels, their public randomness requirement and the remaining field products. Passing these examples neither estimates rare fallback rates nor proves a gain in elapsed time. An honest overrun must retain the entire fixed input and use a sound alternative.

[The energy argument](../intents/I0492-low-energy.md) determines when the preliminary bound actually suffices. There is no per-coordinate range certificate for the canonical low words here.
