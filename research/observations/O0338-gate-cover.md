---
id: O0338
from: [I0443, I0616, I0622, I0630, O0322, O0329, O0334, F4287, F4288, F4289, F4290, F4291, F4292, F4293, E04493, E04496, E04500]
keywords: [Gate alphabet, signed interval, occupied block, dyadic cover, sparse label, weighted histogram, communication, Qwen3-0.6B]
---

# Occupied blocks shorten the long Gate list to 61,475 bytes at the original core

Take all 18 [verified run 69 packets](O0316-public-prefix.md) including repeated controls. Reuse the original signed inputs and [warp encoding](O0329-gate-gaps.md). A dyadic block contains all ranks with one common quotient after removing the dense core. Announce every occupied block. Reconstruct the full registered label for each slot before scoring. The [cover argument](../Akita/GateCover.lean) permits additional legal entries with zero true weights. The [reference](../../bench/akita-opening-chain/research/qwen3-packet/cover_blocks.py) checks containment and maps every old tail integer back to its original signed value at the computed slot. It tests the inclusive maximum, empty lists and the core boundaries separately. The enlarged alphabet is fixed before challenges.

| 1,001-prediction control | Radius | Width | Announced blocks | Active cells | Gate bytes |
|---|---:|---:|---:|---:|---:|
| Exact list | 2,097,152 | 1 | 294,308 | 4,619,684 | 216,338 |
| Largest feasible width at original core | 2,097,152 | 16 | 128,345 | 6,378,896 | 61,475 |
| Largest tested dense core | 3,145,728 | 1 | 50,713 | 6,473,241 | 69,129 |
| Fewest blocks | 3,145,728 | 2 | 50,504 | 6,523,536 | 62,695 |
| Shortest tested code | 2,490,368 | 16 | 89,819 | 6,548,912 | 55,287 |

[All 2,397 feasible choices](../../bench/akita-opening-chain/results/qwen3-packet/cover-options.csv) vary c in steps of 131,072 from the old radius to 3,145,728 and the exponent from 0 through 17. The number of active cells includes 131,072 mass keys, the dense core and every expanded tail slot. The overall cap is 6,553,600. The [policy comparison](../../bench/akita-opening-chain/results/qwen3-packet/cover-prices.csv) uses four bytes for count, radius code and power together. At fixed radius the blocks policy minimizes the number of occupied blocks and favors fewer cells in a tie. If there is a tie between feasible exponents the larger exponent may give a different byte count.

For shape16 the exact list took 286,150 bytes and the fixed-core block code 805. Its active cell count rises from 1,035,430 to 6,440,960. The longer reader scan motivates a [public tree comparison](../intents/I0631-public-fractions.md). The controls here have no GPU timing or valid serialized proof after the change of transcript. Only the size of the proposed Gate field is known.
