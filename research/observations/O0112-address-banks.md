---
id: O0112
from: [I0269, O0111, F1763, F1764, F1765, F1766, F1767, F1768, E02195, E02206]
keywords: [address sumcheck, projected terminal, bank separation, degree, routed selector, common evaluation point]
---

# Four address rounds on three real layers

The [CPU replay](../../bench/akita-opening-chain/research/address-banks/README.md) used the unchanged 294-argument terminal and all 24 slots of the 48-layer control. On each of layers 0, 1 and 47 it checked the two-bank decomposition and the continuation of each recipient's own equation through three address bits and one bank bit. Each of the five [trials](../../bench/akita-opening-chain/results/address-banks/replay.csv) ended with 441 values shared across 24 slots. Substituting the next eight-slot group's vector or changing the last sample changed the checked identity in every one of 240 controls.

| Layer | First vector length | Univariate degree before the bank | Address elements | Paths including first vector |
|---|---:|---:|---:|---:|
| 0 | 0 | 2 | 9 | 4 |
| 1 and 47 | 0 | 9 | 37 | 4 |
| 1 and 47 | 7 | 2 | 9 | 5 |
| Archived control | 294 | 2 | 28 | 15 |

The cost in extension elements per recipient, excluding every path and the common terminal vector, would go from 322 to 9 or 16 in the lower-degree case. Multiplying these counts by 16 gives 5152, 144 and 256 bytes. The replay uses a common hash of the original inputs and abstract copies of twelve short projections. It supplies no measurement of a different Akita proof or its end-to-end cost. [The log](../../bench/akita-opening-chain/results/address-banks/replay.log) also records the unmodified shared opening checks. There is no privacy conclusion.
