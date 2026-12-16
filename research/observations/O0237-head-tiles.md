---
id: O0237
from: [I0419, I0474, I0475, I0476, I0478, I0524, I0525, I0526, F3538, F3539, F3540, F3541, F3542, F3543, O0190, O0236, E03699, E03700, E03701, E03702]
keywords: [Qwen3-0.6B, p1001, raw head energy, dyadic tile, typed limb, query, key, range count]
---

# Halving the energy ranges saves four of 265 occurrences per head row

Recompute the [mixed projections](O0190-head-cells.md) on all 1024 positions and 672 heads of p1001. Use the original Q10 layer inputs and the same mass-five normalization. The new [offset rule](../intents/I0526-head-tiles.md) changes no column used in the rotary calculation. Every head matched the previous numbers of distinct cells, per-band counts and extreme band labels. The 14297 cell lengths range from 67830 through 87145731620969280. All 114376 boundary probes, including modular neighbors, passed.

Among 688128 rows the old 5736 occupied cells now require 10933 distinct labels, choosing the right offset on 181854 rows when trying left first. The [actual widths](../../bench/akita-opening-chain/results/head-tiles/widths.csv) ranged from 32 to 52 bits. Only 38 rows needed two limbs, 679668 needed three and 8422 needed four. Under the [registered head caps](../../bench/akita-opening-chain/results/head-tiles/heads.csv) 104 heads can use three slots and 568 require four. These capacities do not depend on the observed frequencies.

| Layout | Energy leaves | Including label and 256 rotary leaves per row | Energy and label early bits |
|---|---:|---:|---:|
| Two 57-bit distances | 5505024 | 182353920 | 66060288 |
| Four fixed slots | 2752512 | 179601408 | 43352064 |
| Head cap | 2646016 | 179494912 | 41648128 |
| Exposed row widths | 2072768 | 178921664 | 28977129 |

Count one 16-bit low implicitly in each range and an early 14- or 15-bit label. Charge 41 early bits per old distance, 16 bits per reserved high slot in the fixed and head layouts and only the exact high width on exposed rows. No proof encoding or speed ratio follows. In particular the new table has 28594 labels versus 14297, and the [new type system](../intents/I0524-weak-tags.md) also needs binding and an aggregate count. The total comparison excludes the cost of all label functions, additional openings, padding, the rest of attention and the model. See [instructions](../../bench/akita-opening-chain/research/head-tiles/README.md) and [check output](../../bench/akita-opening-chain/results/head-tiles/tiles.log).
