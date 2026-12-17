---
id: I0622
from: [I0001, I0369, I0559, I0580, I0616, I0620, O0316, O0322, O0327, E04445, E04446]
keywords: [SiLU, gate dictionary, monotone set, signed gap, bit slicing, CUDA ballot, sorted tail, proof size, exact encoding]
---

# Can the sparse gate alphabet cost a few bits per entry?

The [packed directions](../observations/O0327-direction-slack.md) leave a 1,177,236-byte gate list. The device sorts and deduplicates the values before forming the weighted lookup. The reader checks a signed bound of 2³⁰, strict order and exclusion of [−c,c), where the dense core c depends on the padded length. The order and all labels are fixed for the current proof. Can the GPU emit a canonical compact list before hashing the shared prefix while preserving those checks?

Map x to x+2³⁰ if x<−c and x+2³⁰−2c if x≥c. The ranks start at 0 and end at 2³¹−2c. Encode the count and each difference minus one with the fictitious preceding rank −1. For a full warp, let b be the bit length of the OR of its 32 gaps. Emit b followed by b little-endian ballots in increasing bit order. Require b≤31, zero padding lanes, the top plane nonzero when present and a checked cumulative rank. A zero-width block still advances by its live count. Keep the original cap on entries, malformed length behavior and full-prefix binding.

Compare other group widths and the marginal number of distinct labels outside larger cores. A fixed larger core may exceed the existing work or address budget. Unlike a reversible change in encoding, adding unused certified labels alters the weighted dictionary. Account separately for verification work on new dense cells and a possible reduction in sparse pairs. Compare with the offline codec, all active ranges and a matched GPU control. The same transcript domains cannot silently reinterpret a previous list.
