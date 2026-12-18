---
id: I0728
from: [I0598, I0726, I0727, O0303, O0380, E05229]
keywords: [4B, folded rotation, auxiliary, projection row, head, sparse jump, energy overlay, coalescing]
---

# Can a rotated head use the same two channel vectors as a direction?

In the previous [shared-row calculation](../observations/O0303-trace-forms.md), a single range stream could serve several adjacent words. Here the auxiliary word and its low residue fall in distinct slabs with independent time and channel points. The columns of both slabs at a given time share the time multipliers of their respective projections. Also the two members of a sine and cosine rotation lie in the same 128-component head, even after the reorder into signed source quartets. This permits two shared channel vectors, plus the phase pair, energy and attention terms. Test both the algebra and the traffic. A row table occupies extra words and a partial transpose changes how the device writes the trace.

Keep the four scalar model claims, signed trace, evaluation order and both streams unchanged. Require byte equality at a fixed request and proof domain. An advantage here would transfer to more heads or a fused terminal. Its contribution to the full request is bounded by the measured cost of constructing those columns.
