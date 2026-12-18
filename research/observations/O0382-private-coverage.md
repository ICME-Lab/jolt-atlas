---
id: O0382
from: [I0730, O0380, O0381, F5500, F5501, F5502, F5503, E05239]
keywords: [Qwen3-4B-Instruct-2507, private band, normalization, boundary sweep, sparse fallback, energy slack]
---

# Fewer than 66 exceptional rows in seven earlier Q40 packets

The [integer scan](../../bench/akita-opening-chain/research/qwen3-4b/private_band.py) took the exact direction records of seven packets from runs 92 and 93. These include common prefixes and repeated states. Of 74752 rows per packet, 74687 to 74692 have a noninitial stride in a band from 8 through 20 with no jump. History sends 59 rows in the high bank and six first strides. Its 1987 signed height edits are independent of this classification. Space has ten jump coordinates on one row. Sum needs 17 coordinates on two rows. See the [counts](../../bench/akita-opening-chain/results/qwen3-4b/band/histories.csv).

A separate [band enumeration](../../bench/akita-opening-chain/results/qwen3-4b/band/bands.csv) uses both registered energies at each of 426226 regular ladder positions. It tests both sides of each integer cut. For the exact cuts the upper bound on Q derived from the lower sign, |C|≤1312000d and N≤cap never exceeds 49385433. The corresponding width never exceeds 5632244285827964. The observed maxima on the seven histories were 34102184 for Q, 2115246622451683 for V and 2603797644349177 for W. These results test the [conditional inequalities](../Akita/PrivateBand.lean). They do not bound the frequency of exceptions on other histories or establish a time on the GPU.
