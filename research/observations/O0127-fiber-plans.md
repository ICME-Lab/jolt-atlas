---
id: O0127
from: [I0323, I0324, I0325, F2295, F2296, F2302, O0043, O0119, E02539, E02586, E02588]
keywords: [typed residual, optimal cover, Akita, packed pair, inner digits, witness, commitment, causal attention, Q10]
---

# Pairing two addresses cuts digits on long Q10 inputs but not on the clipped table

[The program and independent audit](../../bench/akita-opening-chain/research/fiber-plans/README.md) use the three domains in [I0325](../intents/I0325-fiber-plans.md). The [run lengths](../../bench/akita-opening-chain/results/fiber-plans/fibers.csv) include the ordinary zero tail. There are 40 ordinary labels in Q10 and 967 in the clipped table. Reserve one further address for the mark. Two clipped addresses cannot fit in 16 bits even before considering residual sizes.

The [least ordinary table sizes](../../bench/akita-opening-chain/results/fiber-plans/optima.csv) at K=256 addresses per lane are 4422941 bins for the observed Q10 bound and 44180880 for the local 1024-position certificate. A 16-bit pair and an 8-bit singleton have this same capacity. Pairing halves the address count per slot but leaves the number of residual reads unchanged. A larger digit can also carry more bits of each count.

## Akita geometry

There are 37 feasible covers, [74 shapes](../../bench/akita-opening-chain/results/fiber-plans/shapes.csv) and [552 catalog rows](../../bench/akita-opening-chain/results/fiber-plans/plans.csv). Each entry in the comparison below uses the [minimum of that column](../../bench/akita-opening-chain/results/fiber-plans/minima.csv) over the tested address lengths. The columns can use different plans. The last column includes one late tuple table for a recipient. All memory and packet units are bytes.

| Domain | T | Slots | Bits per word | Lanes | Source | Digits | First + recursive | Recipient |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q10-seen | 54 | 1 | 14 | 1 | 2097152 | 1048576 | 3016448 | 335168 |
| Q10-seen | 216 | 1 | 10 | 1 | 35651584 | 17825792 | 7173504 | 92523 |
| Q10-seen | 1024 | 1 | 8 | 1 | 253755392 | 253755392 | 17960704 | 83460 |
| Q10-seen | 1024 | 1 | 16 | 2 | 253755392 | 130023424 | 19508864 | 1127940 |
| Q10-local | 1024 | 1 | 8 | 1 | 412090368 | 412090368 | 22722560 | 83577 |
| Q10-local | 1024 | 1 | 16 | 2 | 413138944 | 209715200 | 24548736 | 1128056 |
| clipped | 1024 | 24 | 10 | 1 | 3737124864 | 1870659584 | 51678464 | 96099 |
| clipped | 1024 | 24 | 11 | 1 | 1157627904 | 578813952 | 35393792 | 112367 |
| clipped | 1024 | 24 | 13 | 1 | 1023410176 | 511705088 | 35842176 | 210668 |
| clipped | 1024 | 24 | 16 | 1 | 1010827264 | 511705088 | 37838592 | 1128156 |

The previous [single and tiled designs](O0119-plateau-plans.md) took at least 236978176 digits in the observed 1024-position Q10 comparison. Pairing reduces this to 130023424, a 45.1% reduction. At the same observed cap the byte singleton ties the two-byte pair on minimum source storage and has a smaller recipient and first plus recursive count. For 24 clipped slots the new 10-bit choice reduces the minimum recipient from 145135 to 96099 bytes but uses over three times the source bytes of the 16-bit choice. The minimum first plus recursive count across the selected clipped plans increases from 34358784 to 35393792. Keep the previous design as a candidate.

The cap on the observed Q10 case cannot be assumed on another input. The signed catalog uses the declared word width even where some states are unused. The search optimizes ordinary bins at each capacity, then screens the resulting shapes. It does not establish the best Akita plan over all covers. The arithmetic omits the cost of producing the cells, proof of the mark, other early and late data, terminal reads and the fraction reductions. No runtime or full proof size follows.
