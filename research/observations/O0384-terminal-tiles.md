---
id: O0384
from: [I0731, O0383, F5504, F5505, F5506, E05244, E05245, E05246, E05247]
keywords: [verifier time, two slab profiles, split dictionary, terminal tiles, signed trace, Qwen3-4B-Instruct-2507]
---

# The same 409796 bytes take 27.37 ms to check

Use precisely the [O0383](O0383-private-band.md) H100 outputs and the same M3 Pro after registration with three workers. The [phase sweep](../../bench/akita-opening-chain/results/qwen3-4b/run94/grouped/reader-phases.csv) cycles through history, space and sum five times and drops the first round for each. This is one local timing experiment. Retain the packet and all random draws, including their order. No GPU work changed.

| History median in ms | [Before](../../bench/akita-opening-chain/results/qwen3-4b/run94/reader-phases.csv) | After |
|---|---:|---:|
| Ranges | 16.615 | 0.575 |
| Screen | 4.197 | 1.256 |
| Lookup | 16.453 | 1.314 |
| Moments | 28.712 | 1.449 |
| Matrix | 23.866 | 0.446 |
| Private direction rows | 6.362 | 0.358 |
| Signed trace | 19.924 | 1.973 |
| Native openings | 21.636 | 19.730 |
| Whole check | 138.355 | 27.371 |

Space takes 27.675 ms and sum 27.084. Registration took 76.069 ms in this process. The [52 checks](../../bench/akita-opening-chain/results/qwen3-4b/run94/grouped/reader.log) include strict rejection of false responses and changed boundaries.

## Which products disappeared?

- Move plane labels to the four head segments before forming any terminal channel. Signed offsets use the same [contraction](../Akita/TerminalTiles.lean) with the constant masks. Apply the two rotary gains separately per layer. Compute 32 channel overlaps for Value and Key. Count indices have only a plane term, a time term and a column term.
- The 684 gate tiles share two slab points. Sum scalar multiples of a common column for the five height blocks. The partial vocabulary block, the layer crossing the slab cut and signed sparse corrections retain their own coordinates.
- Replace 262144 dictionary weights by two 512-entry axes and run endpoints. The 131072-entry mass table has 3370 runs. Account for the first predecessor separately and clip the last successor at the gap limit. Expand only used screen tags and diagonal coordinates.

The verifier still reads the public request, its shortlists and the sparse lists. It projects the registered radius on 151936 tokens and four time profiles on the 64 rotary pairs. These operations remain linear in vocabulary or capacity. The native portion accounts for 72 percent of elapsed time and 55 percent of bytes on history. Differing native medians do not imply any change to native verification.
