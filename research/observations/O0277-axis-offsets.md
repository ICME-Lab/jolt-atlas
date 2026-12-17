---
id: O0277
from: [I0053, I0535, I0575, I0576, I0577, F3862, F3868, F3869, F3870, F3871, F3872, O0276, E04057, E04061, E04063]
keywords: [lossless recentering, signed bits, zero point, minimum width, cyclic witness, signed registration, Qwen3-0.6B, potential, embedding]
---

# Offsetting both axes brings 142 of 149 embedding blocks into one signed byte

Use the [unchanged logical integers](O0276-deferred-updates.md), including the embedding padding. The [screen](../../bench/akita-opening-chain/research/axis-offsets/README.md) divides each matrix into 1024² blocks and allows separate choices across them. The test asks for the narrowest signed two's-complement interval for Wᵢⱼ−aᵢ+tⱼ. The [integer criterion](../intents/I0577-axis-offsets.md) has no rounding error. In the actual independent replay every block had both [offsets](../../bench/akita-opening-chain/results/axis-offsets/offsets.csv) recovering the entire original matrix and a [closed walk](../../bench/akita-opening-chain/results/axis-offsets/paths.csv) excluding one fewer bit. Empty offset lists denote zero.

| Family | Blocks | Raw widths and counts | Minimum widths and counts with both axes |
|:---|---:|:---|:---|
| Embedding | 149 | 8 × 1, 9 × 147, 10 × 1 | 8 × 142, 9 × 7 |
| O | 56 | 11 × 19, 12 × 36, 13 × 1 | 10 × 2, 11 × 51, 12 × 3 |
| Down base | 84 | 8 × 7, 9 × 60, 10 × 17 | 7 × 1, 8 × 60, 9 × 23 |
| Down refinement | 84 | 3 × 84 | 3 × 84 |

In particular block 189, with the sole exception to raw signed 12, fits exactly with a single nonzero row offset of magnitude 384. The [witness for 11](../../bench/akita-opening-chain/results/axis-offsets/paths.csv) alternates on rows 178, 157, 700 and columns 35, 13, 138. Its integer contrast is 6965, exceeding 3×2047 by 824. Clipping −2432 to −2048 only lowers that contrast by 384, so it still cannot fit under these two biases at 11. The other two 12-bit blocks, 238 and 358, already have four-edge witnesses.

With separate packing at the smallest width of each block the [raw, constant, row, column and joint choices](../../bench/akita-opening-chain/results/axis-offsets/summary.csv) respectively need 394919936, 392167424, 384827392, 385613824 and 362020864 bytes for the short arrays alone. The [per-block entries](../../bench/akita-opening-chain/results/axis-offsets/tiles.csv) give another comparison at those joint widths. The procedure used 13394, 1557 and 7473 nonzero offsets for the embedding, O and Down bases. At the same widths direct unsigned-position lists need 10880, 240 and 314 exceptional cells with signed corrections. Both are zero for the refinements. Neither count includes the positions, values or authentication. These potentials are feasible witnesses, with no claim of minimum support.

A width change in a single block need not change an Akita plan shared with other blocks. Any new registration has to bind every offset, remove its contribution at every logical use, and account for public leakage and verifier work. No proof, speed or quality change was measured in this screen.
