---
id: I0781
from: [I0778, I0780, I0608, I0644, I0647, I0648, I0654, I0730, F4104, F4421, F4422, F4443, F4445, F5501, F5502, F5503, E05510]
keywords: [Q4Head38, normalized direction, first passing point, private band, bank, local lift, sparse edit, implicit prefix]
---

# Do both readers determine one exact Q40 direction?

A public fallback in [lead.rs](../../qwen3-4b-proof/src/lead.rs) has explicit moments, up to 64 jumps, and a base case. The more common [private row](../../qwen3-4b-proof/src/rows.rs) has split inequalities and a restricted band. Both use a signed word with at most one edit of ±65536 per coordinate. The complement for a public wide row also checks a separate bank word plus 65520.

Derive the same least passing ladder judgment for both. Reconstruct a small local integer at each coordinate from the unbiased residue and the edited height. Use this to lift the next update without estimating a 72-stage sum. Check the parity correction, cutoff at the first stride, energy slack, epsilon splits and the conservative predecessor. Separate exact row identities from the reductions needed to obtain them. The [GPU search](../../qwen3-4b-proof/device/arithmetic.cuh) can abort outside a fast path. Its attempt limit and intermediate assertions do not constrain a proof accepted by the reader.
