---
id: I0731
from: [I0128, I0371, I0729, F0512, F0920, F2559, F2560, F5499, O0383, E05244]
keywords: [succinct verifier, repeated terminal, plane contraction, interval mass, register, constant run]
---

# Which dimensions survive a complete transpose of the verifier?

Fix a signed early commitment, the three openings and every packet byte in [O0383](../observations/O0383-private-band.md). Separate registration, public request and proof-dependent work. A short reduction only helps if its terminal function is cheap. Test the dimensions that actually multiply after transposing *all* reads against their terminal masks.

A single slab point governs up to 512 gate tiles. On the low axes the width is five repetitions of one channel. The tags differ across planes but are constant on each 128-channel segment. Store their four coefficients, including signed-word offsets, until terminal time. Sum across planes before applying the per-layer gain. Treat the two gate slabs separately even across the layer that straddles the cut. Keep the height edits in the original coordinates.

At the dictionary terminal, split equality weights at the middle address bit. Tabulate two short prefix arrays. Apply the same formula to the current and shifted runs with separate endpoints. Account for the initial predecessor independently. This leaves a cost proportional to the number of changes and the two side lengths. The registered radius is almost incompressible by runs and is a candidate for a different proof.
