---
id: O0234
from: [I0001, I0432, I0446, I0448, I0463, I0517, I0520, I0521, F3498, F3499, F3500, F3501, F3502, F3503, F3504, F3505, F3506, F3507, F3508, O0183, O0230, E03668, E03670, E03671, E03672, E03673, E03675, E03676]
keywords: [normalized skip, frozen updates, direction error, scale ladder, quadratic envelope, mixed product, Qwen3-0.6B, signed range]
---

# Keeping the exact prefix cuts direction drift on frozen Q10 updates

Use all ten histories from the [lane comparison](O0230-lane-permutation.md), 8462 physical positions including the first and 57 stages per position. Each setting covers 482334 rows of 1024 channels. Some histories and some prefixes are shared. Set D=2³² and E=4295D²/4. Multiply the Q10 embedding and every original rounded update by D. At each stage apply the [discrete envelope](../intents/I0521-discrete-radius.md). Prefix keeps every bit of the sum. Decoded uses dH as input to the next fixed update. In both arms compare H/R with x/√(‖x‖²+4295/4) for the original integer state x. Report root mean squared Euclidean length over rows, and maximum length. These errors precede gain and any later projection.

| R | Prefix RMS | Decoded RMS | Prefix max | Decoded max | Prefix rows with third word | High H sites |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 0.00112745 | 0.00283311 | 0.00140382 | 0.02161549 | 457076 | 0 |
| 16384 | 0.00056381 | 0.00141718 | 0.00069568 | 0.01170791 | 403280 | 0 |
| 32768 | 0.00028209 | 0.00070865 | 0.00034934 | 0.00627187 | 302041 | 0 |
| 65536 | 0.00014150 | 0.00035465 | 0.00018524 | 0.00322339 | 202488 | 318793 |
| 131072 | 0.00007162 | 0.00017771 | 0.00009793 | 0.00156525 | 147522 | 813277 |

The last two columns use the exact prefix. A third word is needed by the direct decomposition when k>16. High sites have H outside [−32768,32768). There are 493910016 sites in each setting. Placement and authenticated access to the highs matter even at a low frequency. At R=32768 the mean k is 17.36 bits. The direct layout still uses about 2.63 range occurrences per coordinate before any padding. A smaller number of committed coordinates alone cannot predict a proof speedup.

## Corrections and distinct procedures

Across the ten settings only 58 of 4823340 rows require a changed lower witness. At R=32768 the exact prefix requires 8 rows and 104 corrected coordinates. The peak absolute signed mixed moment in every setting uses at most 55 bits. The first passing discrete divisor differs from the divisor for the exact unrounded energy on 926 rows in this arm. Replacing the discrete choice by its upper bracket would change the model.

Independent arbitrary-precision checks covered 5758 rows including every required correction. Four additional signed single-site controls with the same positive stabilizer force the correction and two controls do not. The proof of an exceptional case without the stabilizer is [F3508](../Akita/DiscreteRadius.lean). Counts are deterministic. No model update has been recalculated with the changed H, no trajectory quality has been established and no Akita commitment is measured here.

See the [procedure](../../bench/akita-opening-chain/research/discrete-radius/README.md), [totals](../../bench/akita-opening-chain/results/discrete-radius/summary.csv), [per-input digests](../../bench/akita-opening-chain/results/discrete-radius/cases.csv), [stages](../../bench/akita-opening-chain/results/discrete-radius/stages.csv), [widths](../../bench/akita-opening-chain/results/discrete-radius/widths.csv) and [exceptions](../../bench/akita-opening-chain/results/discrete-radius/corrections.csv).
