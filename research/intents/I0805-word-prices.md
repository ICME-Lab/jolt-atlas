---
id: I0805
from: [I0778, I0792, I0795, I0796, I0797, I0801, F6015, F6018, F6152, F6172, F6182, F6230, F6241, F6250, F6272, F6280, F6384, E05692]
keywords: [word price, range tree, signed bias, plane 1945, virtual complement, normalization charge, 4096 planes, terminal transpose]
---

# What do both word trees contribute to the signed equality?

Take the 30-coordinate endpoints before the pole subtraction in [gkr.rs](../../qwen3-4b-proof/src/gkr.rs). Derive from their numerical layout the two sets of time and lane vectors and the full array of 4096 plane prices. The marker starts at plane 3069. Keep the tag order and the signs of [ranges.rs](../../qwen3-4b-proof/src/ranges.rs).

Account for the unsigned grid and the virtual ten-bit complement in the signed trace. Partition all remaining prices among heads, readout, matrix and directions, including padding. In the two wide direction intervals the exact sum should cancel the unpaid term in the [prefix](../Akita/Q4Return.lean). No direction inverse or integer shortness can be used to price a check that precedes those conclusions.
