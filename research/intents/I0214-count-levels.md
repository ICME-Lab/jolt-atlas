---
id: I0214
from: [I0001, I0164, I0167, I0175, I0178, I0192, I0199, I0200, I0208, I0210, F0878, F0884, F0986, F1196, F1431, O0055]
keywords: [CUDA, histogram, short witness, count planes, product checkpoint, working memory, recomputation]
---

# What does an extra counter forest cost before descent?

Given a fixed count m for each of 65,536 rows, the j-th plane contributes z−i at row i if bit j is set, and z otherwise. The product is independent of the order of the first multiplications. [The table identity](I0167-multiplicities.md) lets the verifier combine the 32 plane roots by repeated squaring. Compute all those roots and keep every level starting at products of four or eight. Compare a materialized short-leaf array with direct extraction from the original counts. The latter reuses the 32-bit counters until the last consumer. The opening still needs signed bits and descent must restore any omitted level.

Use [the window masses](I0208-window-roots.md) including normalization and all 57 live stages. Check every plane root against an independent formula on deterministic synthetic counts. Measure the two forests separately and report the larger allocation as a sequential workspace. Include device event time, logical bytes and excluded work. Do not infer a full-request time from these kernels.

## Device result

[O0067](../observations/O0067-count-levels.md) measures the upward pass and verifies the entire vector of plane roots for every shape.
