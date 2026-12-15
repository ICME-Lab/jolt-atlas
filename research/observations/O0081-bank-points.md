---
id: O0081
from: [I0226, I0227, I0229, I0230, F1562, F1569, E01933, E01938, E01939]
keywords: [Akita, Maverick, grouped opening, dyadic partition, common point, first witness, partial evaluation, sparse Fold]
---

# Allowing 0.21% padding consolidated 29 model roots into one

For the 399,676,866,560 non-embedding coefficients, [86 catalog shapes](../../bench/akita-opening-chain/results/bank-points/catalogs.csv) supported 32 layouts without padding. Each uses fp64 with degree two, balanced signed 13-bit weights and the three-bit opening basis. Each root was planned separately and each trusted catalog artifact loaded with the requested key. In the [bank designs](../../bench/akita-opening-chain/results/bank-points/summary.csv) the variable count is a cap. A split output uses 4096+1024, an equal one uses 5×1024. The last design below uses a 1024-row partition for every output and permits different inputs inside a polynomial.

| Design | Roots | Read values | Sum of first witness lengths | Largest first witness | Sparse terms per trial |
|---|---:|---:|---:|---:|---:|
| Split, 28, width ≤64 | 47 | 1,569 | 4,603,230,080 | 183,398,016 | 16,200,934,490,112 |
| Split, 28, full width | 25 | 1,569 | 2,131,432,192 | 1,184,016,640 | 10,321,124,261,888 |
| Split, 30, full width | 30 | 476 | 1,846,898,304 | 691,446,912 | 11,628,404,932,608 |
| Equal, 30, full width | 29 | 488 | 1,719,221,888 | 691,446,912 | 12,466,326,208,512 |
| [Single point](../intents/I0230-single-root.md), 30, width 373 | 1 | 373 | 907,175,040 | 907,175,040 | 12,415,676,710,912 |

The equal 30-variable partition minimizes the sum of first lengths among the 32. Three [roots](../../bench/akita-opening-chain/results/bank-points/roots.csv) in each partition consume fewer bits than the height requires and need their partials before completing the row projection. Ten use more than one source digit. The 373-polynomial layout adds 828,833,792 zero coefficients, uses one source digit everywhere and extracts all partials after eight common column rounds. This also changes the input map and which projections can share a local input. The difference is not attributable to padding alone.

The single point decreases the total number of first witness entries by 47.2% relative to the equal 30-variable case. Its largest first witness grows by 31.2%. At 16 bytes per extension element, the 24 dense local vectors across all families grow from 16,215,048,192 to 20,937,965,568 bytes. The unmixed model projections grow from 2,603,417,600 to 6,257,901,568 bytes. The corresponding mixed model vectors are separate and can be recomputed. These are logical lengths. The counted terms include every signed shift and every padded entry for one response attempt, without estimating the memory traffic of parallel kernels.

[The host control](../../bench/akita-opening-chain/results/single-root/control.log) expanded the full setup. For polynomial zero, deterministic weights covering −4095 and 4095 gave identical packed partials and signed responses in Akita's ordinary kernels and in independent row and shift calculations. This tests 1/373 of the weight domain with a synthetic input. It excludes the model commitment, application protocol, proof generation and verification. The [script](../../bench/akita-opening-chain/research/single-root/run.sh) uses the same catalog policy as the [bank experiment](../../bench/akita-opening-chain/research/bank-points/README.md).
