---
id: I0201
from: [I0001, I0118, I0152, I0154, I0186, I0187, I0194, I0195, I0196, I0200, F0733, F1221, F1223, F1226, F1228, F1233, F1234, F1240, F1311, O0052]
keywords: [GKR, product tree, LogUp, challenge elimination, CUDA, synchronization, retained endpoints, projective coordinates]
---

# Which internal edges can bypass a transcript draw and one field element?

[The grand product reduction](https://xn--2-umb.com/24/multi-lookup/#grand-products), [LogUp-GKR](https://hackmd.io/Zn5G9kjiRhuP8cRkgrievw) and [FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L660-L681) motivate the baseline. FlashProve uses a LINE coin to construct an interpolated claim on hidden endpoints. Our weighted protocol retains both endpoints in the clear. The [previous risk bound](I0194-endpoint-risk.md) conditioned on every value of that coin. Would its complete deletion break the prover, the proof or the next reader?

At an interior edge keep the two ordered children A and B at the previous suffix. At the next level send the curvature K and sample r. Its first update is A + r(B−A) + r(r−1)K for every old interpolation coordinate. Its honest K uses only the earlier suffix. A CUDA scheduler can start this reduction without waiting for an intermediate squeeze. Bind both children and K before drawing r. Keep the projection draw of each fraction level after both raw numerator and denominator pairs are fixed. Never replace that fresh coefficient by a public constant. Keep the terminal interpolation wherever only one value is authenticated. A batched equation or a masked child has a different decoding problem.

Consider a second independent change. From a checked product P≠0 and A the reader can reconstruct B. For a projected fraction P=nw+dv+ρdw send d,w and one numerator. The public pivot rule uses w first, then d. Supply all coordinates when P=0. The reader must reject impossible pivots. Check uniqueness and projective alternatives for both branches. The writer already holds all coordinates and should need no inverse. Any time saved in the hash must be weighed against the arithmetic and dependency chain added to the reader. Treat the changed message order as a distinct transcript format.

Count the surviving fields and draws on the real schedule. Compare bytes and independent verification, exercise zeros and both pivots, and separate the number of serial draws from the number of launches and total time. An endpoint compression does not avoid building the table or scanning its leaves.

## Result and scope

[F1316–F1331](../Akita/DirectEdges.lean) justify the direct first update and the same adaptive per-level costs on the shorter tape. The original receipt at a given state is independent of the old coordinate. Removing the draw changes the state, so the two transcripts need different tags. F1323–F1325 give the two raw pivots and a homogeneous alternative. If P=0 the ordinary ordered pair remains necessary with this code. At full height there are 185 scalar and 56 fraction interior crossings. Keeping the last interpolation in each descent leaves at most 3,856 removable arithmetic bytes. The zero cases, reduced crossings and ordinary edges must be distinguishable from already bound data.
