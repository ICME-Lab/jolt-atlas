---
id: O0273
from: [I0169, I0175, I0186, I0216, I0438, I0571, I0573, F0922, F0923, F1474, F2990, F3847, F3848, F3849, F3850, F3851, O0271, E04031, E04032]
keywords: [capped product tree, heterogeneous blocks, GKR, mixed depths, two poles, dyadic partition, GPU readback]
---

# The same padding allowed fewer direct descents and left the grouped forest intact

The [host sweep](../../bench/akita-opening-chain/research/product-slabs/README.md) used the 64 public terminal histories. The [152 packets](../../bench/akita-opening-chain/results/product-slabs/panel.csv) include both layouts with local scoring and a cap of 24 on log₂ slab width, plus 24 controls. Every reader accepted. Every packet retained its old evidence through the histogram and reproduced the predicted tape. The statement domain includes the cap and reduction choice. No packet identity across choices is assumed.

| 64 cases | Direct 21 | Direct 24 | Dyadic 21 | Dyadic 24 |
|---|---:|---:|---:|---:|
| Product challenges | 333,692 | 75,576 | 16,314 | 16,314 |
| Product bytes | 10,232,656 | 2,325,072 | 499,808 | 499,808 |
| Device message reads at cutoff 8192 | 71,288 | 19,380 | 3,306 | 3,306 |

These counts apply [F3851](../Akita/ProductSlabs.lean) to the actual padded widths. The old control has all score edges and the combined control also checks the locally disclosed ones directly. Only the latter change affects the padded edge-round count. The two changes account exactly for the reduction byte deltas. Direct saves 7,907,584 bytes in the product and a further 1,024 bytes in the edge reduction. Dyadic saves 1,632 bytes in the edge reduction alone. Opening sizes vary with the transcript. Public X and D and all local dot products remain a cost.

For request 1245 direct, cap 21 has 37 complete 2²¹-word slabs and one 2¹⁹-word tail. Cap 24 gives depths 24, 24, 24, 24, 23, 21, 19. In both cases this is 78,118,912 words. The product needs 9,533 versus 2,056 draws. Exactly 2,033 versus 526 weighted messages would cross the current device boundary. Distinguish these counts from the actual transfers, including short tails, in [I0574](../intents/I0574-slab-device.md).

[The Lean bridge](../Akita/ProductSlabs.lean) reuses the earlier heterogeneous-product and terminal results on ordered partitions within complete slabs. The [source audit](../../bench/akita-opening-chain/results/product-slabs/axioms.log) covers the five new statements. It leaves the implementation and independence assumptions to separate checks.
