---
id: O0268
from: [I0155, I0529, I0559, I0565, I0568, F3830, F3831, F3832, F3833, F3834, F3835, O0261, O0264, O0266, O0267, E04001, E04002, E04003]
keywords: [Qwen3-0.6B, matching, vertex cover, star decomposition, exact score, repeated token, input embedding, public query]
---

# A mixed cover reduces the sparse table even with the tied input read

Reconstruct the exact-score incidences of [O0266](O0266-vocabulary-proof.md) on all 64 requests. Each leader and each negative outsider contributes one ID-time pair. Check the set sizes against both the [independent screen](O0264-vocabulary-blocks.md) and actual proof records. In the tied arm give one extra time vertex to all distinct input IDs per request. There are 22,956 live input positions (all but the last supplied token of each full sequence), with 7,200 distinct request-ID pairs. Count them even if some coefficient might vanish.

A deterministic augmenting-path search produced a matching and a vertex cover of equal cardinality on each of 256 graphs. Every matching edge was present, both endpoint lists were injective, and every incidence met the cover. This certifies the minimum among star covers by [F3830](../Akita/StarOpening.lean). In every case it used fewer centers than either one-sided grouping before padding. Two channel checks per graph verified the tagged sum, both terminal scatter identities and the repeated input aggregation, using seeded coefficients in the base field.

| Scale | Graph | Edges | Stars | Padded edges | Padded times | Padded IDs | Padded stars | Beats both after padding |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 786432 | Output | 168221 | 11671 | 244736 | 25216 | 74752 | 16896 | 38/64 |
| 786432 | Tied | 175421 | 11735 | 254976 | 25984 | 77312 | 17024 | 38/64 |
| 524288 | Output | 75034 | 9846 | 107008 | 25216 | 32000 | 13824 | 50/64 |
| 524288 | Tied | 82234 | 9910 | 117760 | 25984 | 34304 | 13952 | 52/64 |

Pad each request independently. Every extra input vertex required exactly one more center, but only item 1191 at 786432 and item 765 at 524288 crossed a power-of-two boundary, both from 128 to 129 centers. In the 512-target case at 786432, 5861 output incidences and 136 additional IDs take 242 stars. This gives 256 padded rows versus 8192 edge rows and 1024 padded times. The matched 524288 case takes 207 stars, also 256 padded rows.

The saving is in the sparse bilinear rounds. With two 16-byte elements per such round, the tied comparisons reduce this part of the panel transcript by only 7552 and 6048 bytes respectively versus edges. They still require all exact comparisons, formation of the rows and the selector support. At the 32-row cut the tied selectors touch 1,067,936 and 512,512 weight rows over the panel. A vertex cover does not reduce this support by itself. These observations do not include an integrated proof, a verified chronological state, or a device timing claim.

[Method](../../bench/akita-opening-chain/research/star-opening/README.md), [individual certificates and counts](../../bench/akita-opening-chain/results/star-opening/items.csv), [panel totals](../../bench/akita-opening-chain/results/star-opening/summary.csv) and [axiom audit](../../bench/akita-opening-chain/results/star-opening/axioms.log).
