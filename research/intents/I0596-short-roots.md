---
id: I0596
from: [I0587, I0590, F1655, F3910, F3944, O0025, O0286, O0299, E04225]
keywords: [Akita, signed source, dense polynomial, int16, implicit zeros, commitment, coefficient packing, fold response, H100]
---

# What prevents a signed physical source from serving the full native opening?

The [singleton control](../observations/O0286-signed-graph.md) and [full author](../observations/O0299-trace-layout.md) expand the source to a full canonical array. The model already holds the 737 signed tiles. Trace commitments use 451 signed planes and the histogram uses 200 centered limb planes. These counts exclude only whole zero planes at the end. Even if the switch is useful only for the unchanged registered model, it could avoid one permanent 8 GiB array.

Keep the original field width, model corrections, dimensions, transcript and digit decomposition. Encode absent coefficients as the field zero and read signed words as canonical field values everywhere the initial polynomial is consumed. Check that trailing commitment blocks vanish and partial blocks still contribute. The zero code for a missing physical row must be distinguished from a centered raw word of zero. The latter represents −32768. No assumption is made about the width of dense public matrices, recursive witness digits or a corrected logical inference weight.

Compare all three root sources with the old representation in the same H100 binary. Use unrelated token histories on a captured graph, independent verification, full packet identities and malformed input recovery. Measure fixed memory as well as latency. The two extra zero-extension checks can have a different cost on each access pattern.

[The signed prefix experiment](../observations/O0300-short-roots.md) resolves this for the three current roots. The saved reservation matches the exact storage count. Opening time by itself did not decrease on the large case. Revisit wider sources if a future profile changes an actual stored plane.
