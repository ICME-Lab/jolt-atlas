---
id: O0329
from: [I0622, O0316, O0327, F4247, F4248, F4249, F4250, F4251, F4252, E04447]
keywords: [sorted Gate alphabet, bit plane, differential coding, proof bytes, signed order, warp ballot, Qwen3-0.6B]
---

# Signed gaps shorten all 18 archived Gate tails

Take each verified [run 69 packet](O0316-public-prefix.md) including the repeated controls. Parse only its sorted tail, delete the dense interval from the signed rank space and subtract the ordinal increments. Count the four-byte length, one byte per warp and four bytes per [bit plane](../../bench/akita-opening-chain/results/qwen3-packet/gate-widths.csv). The [local reference](../../bench/akita-opening-chain/research/qwen3-packet/gaps.py) recovers every original integer in order with [the two inverse maps](../Akita/GateGaps.lean). The counts total 4,448,810 entries with 1,483,327 zero gaps. This corpus is neither independent nor length balanced.

The [lengths](../../bench/akita-opening-chain/results/qwen3-packet/gate-gaps.csv) fall from 17,795,312 to 2,762,741 bytes across these files. A 16-lane group needs 2,738,890 in total. Elias gamma lengths for gap plus one, rounded up per file, total 2,704,972 including the same count. On the 1,001-target vector the four figures are 1,177,236, 216,338, 214,789 and 224,437. A single outlier can widen the entire group. In particular the first gap of a sparse signed tail can be close to 2³⁰.

At 1,024 source positions the current symmetric core extends to 2,097,152. An [enlarged core](../../bench/akita-opening-chain/results/qwen3-packet/gate-core.csv) of 3,145,728 would leave only 50,713 entries and 69,129 bytes on the vector. It increases occupied cells by 1,853,557 to 6,473,241 of 6,553,600. Only 131,072 sparse entries would then fit for any trace. The live set changes with the data and the current prefix may use up to 2²¹ entries. Keep the existing core for a direct device comparison.

The model, its gate rounding and the committed table are unchanged by the reversible code. The [wire format](../intents/I0622-gate-gaps.md) requires a distinct domain and an updated reader. These are offline byte counts. They establish neither an H100 runtime nor sublinear growth in sequence length.
