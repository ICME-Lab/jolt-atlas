---
id: O0063
from: [I0204, F1364, O0058, O0059]
keywords: [vocabulary projection, folded cover, representative rows, memory, Q10, matched comparison, Metal]
---

# Saving vocabulary scores changes only part of the online cost

[Three rotations](../../bench/akita-opening-chain/results/score-options/matched.csv) ran a single M3 Pro executable with four Rayon workers, full retention, the same request bytes, and a different first variant each time. The controls used the prefix panel and the original dense representative proof. The third variant retained the representative assignment and replaced both public matrices by reductions. Repetition regenerated identical public material within each variant.

| Panel | Sent proof bytes | Median internal online seconds | Median reported peak bytes | Median head trace milliseconds |
| --- | ---: | ---: | ---: | ---: |
| Full vocabulary | 303,349 | 65.067 | 6,506,500,928 | 964.92 |
| Dense cover | 6,592,588 | 62.455 | 7,031,624,448 | 806.73 |
| Folded cover | 311,560 | 62.910 | 7,070,060,736 | 803.84 |

The folded cover beat the full panel in all three blocks. The decrease in the median head trace was only 161 ms. The rest of the difference cannot be attributed solely to that trace. Compared with the dense cover the sign changed between blocks. Using a known cover also leaves an extra 151,936 bytes of reusable registration data. See [O0059](O0059-compact-cover.md) for the checked scores.

Three local blocks do not establish a CUDA advantage or performance on a different input. Include the cost of finding a cover in a deployment comparison.
