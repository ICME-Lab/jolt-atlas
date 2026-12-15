---
id: O0065
from: [I0207, O0062, F1403, F1417]
keywords: [nonuniform work, transcript grinding, Q10, application challenges, nonce encoding, Akita, latency]
---

# A few expensive draws and thousands of cheap draws are different costs

Four [1,001-prediction proofs](../../bench/akita-opening-chain/results/guard-budget/receipts.csv) using the same reduced full vocabulary shape and ordinary Akita were accepted by a separate reader. The [four recorded packets](../../bench/akita-opening-chain/results/guard-budget/public.csv) use the reserve 32 scenario of [I0207](../intents/I0207-guard-budget.md). Every one of 4,530 application challenge calls per request matched the price table and public context. Of these, 260 still use assumed losses. Each price refers to one fresh query under those assumptions.

| Local target | Work words | Work bytes | Expected application trials | Trials through the first hits | Packet bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 116 | 3 | 6 | 131,076 | 74,527 | 299,658 |
| 120 | 6 | 10 | 2,097,236 | 142,244 | 299,526 |
| 124 | 262 | 269 | 33,556,816 | 21,667,639 | 299,821 |
| 128 | 4,518 | 4,568 | 536,925,900 | 840,785,283 | 304,053 |

At 128 the two large searches account for more than 99.98% of expected application trials. The remaining 4,516 guards have an expected total of only 54,988 candidates. A separate CUDA launch per small search could be material even if the arithmetic was free. The [individual receipts](../../bench/akita-opening-chain/results/guard-budget/nonces.csv) record Mac timings at the original positions. They combine one deterministic input with different transcript prefixes. Comparing their wall times directly would conflate price and the first hit.

The [102 negative inputs](../../bench/akita-opening-chain/results/guard-budget/reject.csv) include noncanonical, overwide, absent and changed nonces, altered work schedules, changed final tokens and modified openings. The reader also rejected changed points, evaluations and order for each of the six groups. The observed cases do not imply an aggregate error bound.
