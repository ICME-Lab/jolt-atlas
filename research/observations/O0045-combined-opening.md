---
id: O0045
from: [I0113, I0127, I0170, I0171, I0172, I0175, I0178, O0035, O0040, O0041]
keywords: [Akita, joint opening, commitment profile, public proof size, transcript, Qwen3-0.6B, fixed catalog, arithmetic messages]
---

# Grouping the last two openings saved about 72 kB with the catalog included

[Four pairs of proof formats](../../bench/akita-opening-chain/results/multiple-roots/grouped.csv) used the same registered Q10 model, requests, per-group reads and arithmetic lengths. Each comparison moved the weight and model digit groups into the final Akita opening. Over eight cases per pair this saved 73,939 to 75,098 proof bytes. Charging the full extra public catalog on each request gives savings of 71,601 to 72,734 bytes. The model and the original model catalog are included on both sides of that comparison.

| p1001 | Arithmetic and other packet data B | Separate openings B | Combined opening B | Net saving including catalog B |
|---|---:|---:|---:|---:|
| batched to single | 948,032 | 150,475 | 76,148 | 71,989 |
| late to lateall | 783,344 | 150,687 | 76,108 | 72,241 |
| split to joined | 686,176 | 150,457 | 76,211 | 71,908 |
| wide to wideall | 616,080 | 150,553 | 75,994 | 72,221 |

All eleven files outside the changed catalog and openings matched byte for byte in every comparison at height 1,024. For heights 64 and 256 the final 256-byte state commitment changed under the new schedule. So did the downstream `products`, `qa-products` and `reduction` transcripts. The [file comparison](../../bench/akita-opening-chain/research/causal/compare_groups.py) checks the complete remaining prefix of `state`, including the high-word commitment. It records the other common files separately. An equal byte count alone would have missed this distinction.

The [aligned catalogs](../../bench/akita-opening-chain/results/aligned-openings/aligned.csv) preserve the two accelerated model projections. Other commitment parameters remain subject to planning. Combining openings extends the lifetime of the private data used to open them. A reduction in communication does not establish a reduction in peak prover memory.
