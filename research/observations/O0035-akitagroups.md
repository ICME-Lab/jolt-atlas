---
id: O0035
from: [I0030, I0111, I0113, I0120, I0168, F0356, F0357, O0010, O0033]
keywords: [Akita, grouped opening, recursive witness size, setup matrix, multiple points, projection lifetime]
---

# Three groups reduce estimated opening work at all three heights

[The 27 validated schedules](../../bench/akita-opening-chain/results/channel-slots/layouts.csv) use the [same planner and profiles](../../bench/akita-opening-chain/research/causal/layouts.rs) as [the channel table](O0033-channel-slots.md). The field, signed source contract and opening basis are fixed. The two alternatives are attention plus an independent opening for high words and state, or one opening with attention and high words precommitted and the state group last. The high words use an eight-bit commitment bound, the others sixteen. Every evaluation point is still group-specific.

|Padded positions|Two openings, output words|One opening, output words|Fewer output words|Estimated payload saving in bytes|
|---:|---:|---:|---:|---:|
|64|66,946,432|64,460,672|2,485,760|78,997|
|256|83,243,648|73,171,328|10,072,320|79,112|
|1,024|116,339,840|110,956,672|5,383,168|79,228|

The total counts the root and all recursive outputs. At the full height the shared root alone has 101,918,720 words, close to 77,365,376 + 24,592,384 in the separate roots. The recursive parts account for 5,344,128 of the saved words. The setup estimate becomes 29,016,064 elements, equal to that of attention alone. The planner never measured live memory or how long a retained witness stays live. It does not establish a timing gain, the byte size of an actual proof or the soundness of the composition.
