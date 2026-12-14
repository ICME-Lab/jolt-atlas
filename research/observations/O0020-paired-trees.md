---
id: O0020
from: [I0156, F0754, F0758, F0761, F0762, F0763, O0018, O0019]
keywords: [paired trees, LogUp-GKR, communication cost, peak memory, implicit leaves, Qwen3-0.6B]
---

# Grouping shortened the trees but added work to the long fraction phase

The [full requests](../../bench/akita-opening-chain/results/grouped/compare.csv) use the same Qwen3-0.6B Q10 weights, model registration, bit data, hint files and public residual and attention side streams as [the linked control](O0019-embedding-transport.md). For pmax both runs retain the exact-score cover with its public inputs. For the other seven requests they use the linked scalar. [The comparison](../../bench/akita-opening-chain/results/grouped/grouped.csv) checks the hashes of the identical files and the actual lengths of the two changed reductions and three openings. The model reduction has unchanged length.

| Padded height | Residual bytes saved | Gap bytes saved | Last output planes | Fraction bytes saved | Tree bytes saved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 202,048 | 0 | 98,128 | 50,400 | 350,576 |
| 256 | 251,328 | 0 | 124,752 | 80,864 | 456,944 |
| 1,024 | 305,984 | 216,832 | 94,912 | 118,496 | 736,224 |

The exact identities in [PairedTrees.lean](../Akita/PairedTrees.lean) predict all eight tree deltas. On p1001 the full packet fell from 11,464,308 to 10,727,962 bytes. In that run 1,001 greedy predictions were checked against 151,936 candidates each. The old and new verifying processes took 0.51 and 0.52 s. The ordinary p54 request went from 2,625,940 to 2,275,178 bytes. [Replay instructions](../../bench/akita-opening-chain/research/causal/README.md#check-the-grouped-trees).

In the five single runs with 1,024 positions the fraction phase took 6.08–6.44 s, up from 5.14–5.31 s. The three shorter cases moved in the opposite direction. The new prover regenerated the implicit fraction numerators and denominators during parent generation, the first bottom quadratic and the first interpolation. Holding only the merged parents and higher nodes bounds the size of that tree. Peak process usage moved in both directions. On p1001 it rose from 7,582,484,224 to 7,787,775,680 bytes. On wiki00 it fell from 6,974,424,064 to 6,710,070,848. The host was an M3 Pro with four Rayon threads, partial Metal assistance and background checks. These observations identify a cost to isolate. They cannot establish a throughput difference on a dedicated machine or on CUDA.
