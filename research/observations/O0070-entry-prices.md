---
id: O0070
from: [I0140, I0207, I0211, I0215, I0219, F1488, F1490, F1493, F1494, F1495, F1496, O0068]
keywords: [model entry, Q10, shared time, digit projection, model tags, transcript boundaries, work schedule]
---

# The last row draw, time, digits and tags precede both stamp messages

The [reader trace](../../bench/akita-opening-chain/results/entry-prices/entry.csv) for the all120 p1001 packet has a 32-byte message at embedding round 11, then four draws, then 16 bytes each at sites 80/0 and 80/2. [Checking all 50 reduction draws](../../bench/akita-opening-chain/research/entry-prices/entry.py) against the I0215 ledger also gives a [partition of 9,510 tag addresses](../../bench/akita-opening-chain/results/entry-prices/tags.csv). The 485 matrix tags cover 336 body products and 149 vocabulary tiles. There are 1,001 selected rows, one embedding check, 156 digit checks, one padding scalar and 7,866 gate terms. The last use the low 18 digit bits and occur in 342 groups of 23. See the [model reduction](../../bench/akita-opening-chain/research/qwen-fold/response.rs) and [gate layout](../../bench/akita-opening-chain/research/qwen-fold/mlp.rs).

For a fixed surviving discrepancy as in [F1490](../Akita/EntryPrices.lean), the separate time and digit costs are 10 and 24 in units of one inverse extension-field size. For a single ideal response the cost of all four draws is at most 25 for independent tags or 31 for short tags. The latter uses a spare address. The recorded packet used the independent tags. Short tags and different response boundaries are calculations.

In the [260-call subset](../../bench/akita-opening-chain/results/entry-prices/prices.csv), replacing the two 32-unit reserves reduces the unguarded short-tag sum from 1,018 to 988. Treating the four draws as a unit further reduces it to 975 over 257 responses. At local target 124, the three expected trial counts are 10, 4 and 4. The corresponding fixed-path terms in units of 2⁻¹²⁸ are 960.5, 966.5 and 950 to one decimal place. The separate calculation retains three units per embedding round outside the joint response. The independent control starts at 1,002 and falls to 972 or 959.

Reproduce with `python3 -B research/entry-prices/entry.py results results/entry-prices` from the opening-chain benchmark. The [axiom checks](../../bench/akita-opening-chain/results/entry-prices/axioms.log) apply to the mathematical implications. The trace confirms order and sizes. It cannot establish that all upstream errors reach those forms, all false continuations fail, or the transcript implements independent oracle responses. These costs exclude the rest of the proof.
