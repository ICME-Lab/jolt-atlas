---
id: I0794
from: [I0778, I0789, I0790, I0791, I0792, I0793, I0640, I0724, F4380, F4381, F4385, F4386, F4387, F4388, F5954, F5958, F6036, F6073, F6105, F6182, F6201, O0417, O0418, E05610]
keywords: [nine cubic rounds, ten active dimensions, deferred matrix terms, twenty one columns, segment projection, signed edits, Q4Head38]
---

# What scalar does the four-segment matrix argument authenticate?

The [current reader](../../qwen3-4b-proof/src/matrix.rs) uses nine cubic row rounds, ten quadratic rounds over active pairs and 21 quadratic rounds over a column lane and tile. Revisit the delayed terms in [I0640](I0640-matrix-terminal.md). There are 684 Up times Down groups and 288 Value times output groups with 52 padded rows. The physical opening covers four segments of 4096 tiles and the registered edits change only the logical coefficients.

Model a single row polynomial whose linear terms include the tied head, input, coarse gaps, query, key, value and gate keys. Fold the row selectors and matrix reads separately. Keep direct Value reads outside the matrix in the second delay. The all-ones active address weights the linear terms, the all-ones column address weights the direct Value contribution. Both products of coordinates can vanish.

Prove the matrix terminal theorem through the actual two scalars, projected data and packet chronology. Relate its operands to the specific 36-layer trace, physical tiles, editable entries and three joint openings. Distinguish a typed algebraic interface from certification of every Rust line and from the cryptographic justification of the common candidate.
