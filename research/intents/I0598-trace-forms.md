---
id: I0598
from: [I0128, I0590, I0595, F3981, O0299, O0301, E04236, E04238]
keywords: [trace coefficient, rank, separable projection, rotary embedding, remainder, channel alignment, CUDA, split-eq]
---

# How much of a trace coefficient is really a function of both row and channel?

Each range word uses a time factor and a channel factor shared by a group of 128, 256, 512 or 1024 words. The [profile](../observations/O0301-phases.md) puts about 35 ms in preparing 451 planes. A direction is shared across 1024 columns and a head across 128. Can the [split of high and low coordinates](I0128-shared-bins.md) remove most multiplications from the dense pass without adding a new challenge?

Four consecutive words for each direction share a channel vector. The two projection words per tile are also aligned. The 84 blocks of five words starting at 452 require care. The signed low and the two rounding words may use different channels from the final two rotation words. Classify exactly which words share their channels. Preserve the sign of the quarter turn at the paired index, the two value-head contributions and the centered inactive trace.

Compare the same captured proof with and without the row calculation on one H100. Use the [same in-place layout](I0595-trace-layout.md) with original jumps and check every power-of-two transition. Compare allocation and complete time as well as the trace stage. Precomputing a row coefficient can trade arithmetic for excessive memory traffic.

[Time sharing](../observations/O0303-trace-forms.md) removes about 23 ms of the 1024-source trace reduction. [The exact boundary cases](../Akita/TraceForms.lean) depend on the current ordering of the 84 five-word groups. A different assignment must establish its own equalities first.
