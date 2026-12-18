---
id: I0738
from: [I0734, I0736, E05273, E05276, I0592, F4353, F5510, F5511, F5512, F5513, O0387, O0388, O0389]
keywords: [GPU prover, GKR, memory coalescing, signed keys, reflected gap, cache, affine weight, compact trace]
---

# Can one live slab reproduce the fastest proof at lower memory cost?

The full-site cache in [O0387](../observations/O0387-aligned-weights.md) adds nearly 14 GB of allocated memory for 1024 slots. Use the same row weights at two times. During histogram preparation compute weights from the time coefficient and two row vectors. After the binding and draws, reconstruct each slab in the same site order and emit its signed keys, weights and first fraction together. Give each dictionary entry and padding its original weight and key. Include zero mixture cases. Only this slab has to remain while descending the tree.

Retain only live gaps. For a square with 2h positions, store the bottom half in h by 2h positions. Put strict pairs of the top half into the reflected holes. Keep the first h diagonal entries separately. Pack the resulting rectangle as one low word per site and one high bit. A reflected warp reverses its lane bits. Shared high words may receive contributions from two different rows.

In a second experiment change only the physical addressing of the large product and fraction tree levels. For N≥2^23 records use blocks with 8 lanes and q=N/2^20 low addresses per lane. Logical lane and low coordinates exchange places in memory. Put each set of 8 components contiguously. The low width supports groups of two in ascent, four for the first curvature and eight in the fused carry. The representation returns to dense in the short suffix. Apply each multiplier at the original logical index and retain the high factor when constant over a tile. Extra indexing and scattered initial stores might outweigh the benefit. Measure on the H100 and compare complete packets.
