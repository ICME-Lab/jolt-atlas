---
id: O0144
from: [I0165, I0357, I0414, I0419, F2800, F2801, F2802, F2803, F2804, F2805, F2806, F2807, F2808, E02898, E02899, E02901, E02902]
keywords: [integer RMSNorm, square root, inverse image, dyadic denominator, table size, padding, short digits]
---

# Two shifts cross a directory boundary and another saves two words

Enumerate every nonempty preimage of [the shaped direct RMS divider](../intents/I0419-root-grid.md) for the stated 15 bands. At each shift the bins cover a contiguous range of integer roots from 65536/2ᵘ to floor(2147450881/2ᵘ) inclusive. All endpoints match the forward selection. Assuming an isolated table with padding to a power of two, selected totals are

| u | Tuples | Padded | Widest energy interval | Slack bits |
|---:|---:|---:|---:|---:|
| 0 | 272084 | 524288 | 281457797496820 | 48 |
| 1 | 272084 | 524288 | 70364449374205 | 46 |
| 2 | 255700 | 262144 | 17591649206272 | 44 |
| 4 | 227418 | 262144 | 1099478081536 | 40 |
| 6 | 196101 | 262144 | 68717381632 | 36 |
| 7 | 179969 | 262144 | 17179345920 | 34 |
| 8 | 163712 | 262144 | 4294836736 | 32 |
| 9 | 147392 | 262144 | 1073709312 | 30 |
| 10 | 131040 | 131072 | 268427392 | 28 |

At u=8 the two distances each lose one test and one early word relative to u=7. At u=2 and u=10 the separately padded dictionary halves. An increase in u can encode extra phase precision or a coarser output. The two changes can affect model quality differently. These counts omit branch selection, polynomials, count encodings and any joint padding with other tables. They do not imply realizable end-to-end savings.

See [all bands](../../bench/akita-opening-chain/results/root-grid/bins.csv), [enumeration](../../bench/akita-opening-chain/research/root-grid/README.md) and [axiom checks](../../bench/akita-opening-chain/results/root-grid/axioms.log).
