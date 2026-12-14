---
id: O0028
from: [I0164, F0834, F0835, F0839, F0840, O0026, O0027]
keywords: [range proof, small values, grand product, GKR, 16-bit words, signed moments, common shift, memory traffic]
---

# The first two rounds can share the unsigned leaf pass

On the local M3 Pro with four Rayon threads and the Metal Q10 trace, compare the grouped proof from revision `b92c1f8dc` with the [delayed shift](../intents/I0164-product-leaves.md). All 16 public files agreed on [each of eight requests](../../bench/akita-opening-chain/results/product-leaves/paired.csv). The [plain verifier](../../bench/akita-opening-chain/results/product-leaves/replay.log) accepted them and the exported example archive was byte identical.

At height 1,024 the [87 trees](../../bench/akita-opening-chain/results/product-leaves/leaves.csv) use 1,210,056,704 leaves and 1,361,313,792 signed statistics before weighting. The sum of state tree time and attention range time dropped by 0.881 to 1.253 seconds over five pairs, with a median saving of 1.095 seconds. The new grid and word reread together took a median of 1.052 seconds inside that time. Full process savings ranged from 0.65 to 1.22 seconds, with a median of 1.08 seconds. The short Japanese pair took 0.02 seconds longer.

Omitting the first half-size extension table avoids 9,680,453,632 logical bytes of writes in aggregate. The next table still accounts for 4,840,226,816 bytes across those trees. The median paired change in the whole-process peak was an increase of 76,070,656 bytes. This is a one-run comparison per input with host-side trees. It gives no estimate of physical bandwidth and does not predict a CUDA speedup.
