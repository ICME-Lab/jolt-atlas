---
id: I0238
from: [I0001, O0086, I0237]
keywords: [RunPod, network volume, cache, compressed weights, restartable download, registration reuse, cold read]
---

# How much of the fixed model cost survives a change of worker?

The 232,134,674,688 original bytes and a full second transposed copy exceed a 300 GB volume. Keep the original public GGUF bytes in independently restartable ranges and retain compact derived data separately. Preserve the five source digests and the independent integer checksum in [O0086](../observations/O0086-compressed-source.md). Partition the storage cost between this shared source, static conversion metadata and any materialized Akita registration. Reuse a derived result only when it agrees with a local reference from a previously validated run. A stored digest under the same trust boundary as the stored result cannot authenticate the model.

Measure the initial network fill, the first read after attaching to a different worker and the cost of verification and preparation separately. Report bytes divided by elapsed wall time, concurrency, which caches could be warm and whether the reader overlaps computation. Charge storage even when no Pod is active. Compare the reach of changing the model input path with the online opening, integer trace and verification costs in [I0001](I0001-goal.md).

[O0289](../observations/O0289-volume-move.md) narrows the retained set to the current Qwen experiments. Only 3.44 GB were needed for the model, conversion artifacts, embedding and compiled caches. The original 300 GB sizing depended on keeping Maverick resident. Revisit the allocation before evaluating a larger model.
