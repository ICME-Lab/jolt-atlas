---
id: O0083
from: [I0226, I0229, I0230, O0081, E01944, E01945]
keywords: [Akita, trusted schedule, opening basis, height, point grouping, batch width, padding, Maverick]
---

# Reducing the number of model points can outweigh padding

The [unrestricted scan](../../bench/akita-opening-chain/research/bank-points/README.md) fixes the pinned fp64 profile and a three-bit opening basis. Concatenate all pieces of the same height before splitting into polynomials and groups. This permits a different input map in every column and requires the varying factors to remain in the local projection. The [184 shapes](../../bench/akita-opening-chain/results/scale-screen/catalogs.csv) yielded [150 complete designs](../../bench/akita-opening-chain/results/scale-screen/screen.csv). In the [twelve cases](../../bench/akita-opening-chain/results/scale-screen/basis.csv) where the opening width equals the source ring dimension, the actual method was packing with subring dimension half the ring dimension.

For each output partition the table gives the smallest sum of first witness lengths within this grid. All three use a width cap of 512. The PCS column count and the model row height are different parameters.

| Height policy | Variables | Coefficient slots | Roots | Model values | First witness entries |
|---|---:|---:|---:|---:|---:|
| Uniform 512 | 30 | 400,505,700,352 | 1 | 373 | 907,175,040 |
| Dyadic up to 8192 | 29 | 402,653,184,000 | 6 | 750 | 1,461,022,848 |
| Uniform 8192 | 31 | 485,331,304,448 | 1 | 226 | 970,728,576 |

At 512 rows, materializing the model and 24 inputs before combining repeated columns already costs [312,287,232,000 bytes](../../bench/akita-opening-chain/results/scale-screen/layouts.csv) at 16 bytes per entry. The 1024-row design in [O0081](O0081-bank-points.md) reaches the same first length using 52 distinct input vectors per recipient. Its row pieces fit the 373 polynomial slots with no change in the catalog key. Planning does not establish feasibility of the projection or the later recursive proof. The experiment does not optimize over all heights, widths, fields or commitment schemes.
