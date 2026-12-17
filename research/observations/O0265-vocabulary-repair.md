---
id: O0265
from: [I0278, I0559, I0563, I0564, F3808, F3809, F3810, F3811, F3812, F3813, F3814, F3815, O0261, O0264, E03967, E03968, E03969, E03970]
keywords: [Qwen3-0.6B, triangular number, sparse correction, public offset, weighted sumcheck, affine map, vocabulary projection]
---

# Local rescaling removes most of the sparse equality reads

Repeat the [fixed scale 524288 projection](O0264-vocabulary-blocks.md) on the same 17,375 decisions, using the shortest derived-cap prefix. Keep all original leader and outsider requirements. Count two range words per aligned block after repairing it with changes to the triangular argument. [F3809](../Akita/VocabularyRepair.lean) needs a reported residual equality only at negative offsets. Include exact original comparisons at all negative nonleaders. Every trial selected all 75,034 negative sites, including leaders. All fixed-width original pass counts reproduced by request.

| n | Changes allowed | Changes | Equality reads | Nonunit slopes | Words | List bits |
|---|---|---:|---:|---:|---:|---:|
| 16 | Full offsets | 4084216 | 3314997 | 0 | 329986000 | 287519480 |
| 16 | Offset grid | 4085688 | 3315240 | 0 | 329986000 | 276240368 |
| 16 | Affine grid | 4087776 | 111898 | 3205163 | 329986000 | 228100008 |
| 32 | Full offsets | 25030567 | 17121880 | 0 | 164993000 | 858444077 |
| 32 | Offset grid | 25054443 | 17131020 | 0 | 164993000 | 725770216 |
| 32 | Affine grid | 25080400 | 111967 | 17034715 | 164993000 | 485574372 |

For n=16 use the unclipped rounded mean μ as the default center while keeping the threshold at c=min(65535,μ). This rescued 256,314 failing blocks and lost 5,199 others. The net improvement on this panel does not imply improvement on every row. Under that default the full-offset count is minimal by the largest-saving bound. The particular coding and centering need not minimize bits.

At an illustrative 16 bits per tested word, paying three bits per row to select one of five widths gives 126,303,922 words and 728,536,650 list bits for the affine arm. The resulting sum 2,749,399,402 exceeds the 2,662,677,863 for the dyadic words and branch flags alone. The dyadic control also needs signed displacements. Neither proxy includes binding high digits, padding, model openings, original comparisons, verifier work or proof arithmetic. The fixed layouts are useful controls for a measured comparison. A smaller list of equalities can demand higher degree and more public coefficients.

See [method](../../bench/akita-opening-chain/research/vocabulary-repair/README.md), [fixed widths](../../bench/akita-opening-chain/results/vocabulary-repair/fixed.csv), [fixed totals](../../bench/akita-opening-chain/results/vocabulary-repair/fixed-total.csv), [per-row choices by request](../../bench/akita-opening-chain/results/vocabulary-repair/row.csv) and [choice totals](../../bench/akita-opening-chain/results/vocabulary-repair/row-total.csv).
