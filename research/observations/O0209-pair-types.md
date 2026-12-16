---
id: O0209
from: [I0110, I0147, I0493, I0495, I0496, I0497, F3370, F3371, F3372, F3373, F3374, F3375, O0205, O0207, O0208, E03530, E03531, E03532, E03534]
keywords: [24-bit pair, shared type, exact rounding, dyadic split, early words, range alphabet]
---

# Most blocks of 64 pairs share an admissible type

Use all ten [ordered-pair inputs](O0208-short-pair.md). With [the 2048 types](../intents/I0497-pair-types.md), 9225372 of 9545136 starting blocks shared a type without subdivision (96.6500%). All 610888704 pairs were reconstructed exactly. The [partition](../../bench/akita-opening-chain/results/pair-types/sizes.csv) has 10147200 leaves. Among all pairs 9393562 do not admit every type and 84795 admit at most eight.

At p1001, 73007 splits give 1228079 leaves. A [public description](../../bench/akita-opening-chain/results/pair-types/counts.csv) takes 631110 bytes for the chosen codes and tree. Sending the split flags alone would take 162483 bytes. This excludes headers and other proof costs. The [types](../../bench/akita-opening-chain/results/pair-types/types.csv) depend on the values even though the admissible family does not.

| p1001 | State | Q/K |
|---|---:|---:|
| Remainders | 59768832 | 88080384 |
| Old ordinary occurrences for these remainders alone | 119537664 | 176160768 |
| O0205 lows and grouped highs | — | 111708966 |
| Three words per pair | 89653248 | 132120576 |
| Early words with one type index per block | 30381522 | 44771165 |
| Extra weighted occurrences for that option | 497106 | 730973 |
| Early words with four scalars per block | 31872840 | 46964084 |
| Ordinary occurrences including eight per block | 93630096 | 137968360 |

The ordinary state path saves both early words and ordinary occurrences over the original format. For Q/K the grouped-high option already has fewer logical occurrences, while its ungrouped early highs use up to one word per coordinate before removing public zeros. Include the centered rotation residues separately. The [experiment](../../bench/akita-opening-chain/research/pair-types/README.md) compares representations and reconstructs the exact inputs. It does not prove the new grouped terminal with Akita or measure its runtime.
