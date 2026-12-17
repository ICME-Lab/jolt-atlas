---
id: O0323
from: [I0078, I0583, I0613, I0614, F3898, F4159, O0306, O0316, O0320, E04395, E04397]
keywords: [QKV projection, sparse correction, signed high digit, channel concentration, full time column, Qwen3-0.6B, public advice]
---

# QKV corrections concentrate along time columns

Read the public signed high lists in [18 verified packets](../../bench/akita-opening-chain/results/qwen3-soundness/paired/verified.csv). A channel is a projection plane and a local output coordinate, shared over all time. The same history is repeated under several interfaces. These are controlled comparisons with different positions, target counts and policies. They are not independent prompts. [Each high word](../../bench/akita-opening-chain/results/qwen3-packet/carry-digits.csv) is nonzero and in [−3,3] on these packets. The actual format allows absolute values through 32.

| Case | Positions | Edits | Channels used | Largest row | Remaining with 1,024 slots | With 4,096 | With 8,192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vfresh | 1,024 | 570,670 | 7,089 | 1,035 | 90,416 | 4,463 | 0 |
| p1001 | 1,024 | 511,975 | 6,335 | 1,037 | 82,224 | 3,396 | 0 |
| constant | 1,024 | 466,192 | 2,838 | 698 | 22,924 | 0 | 0 |
| shape1024 | 1,024 | 644,438 | 7,375 | 1,320 | 78,593 | 6,602 | 0 |
| sample | 244 | 149,911 | 5,957 | 1,106 | 34,890 | 2,193 | 0 |

[Counts](../../bench/akita-opening-chain/results/qwen3-packet/carry-counts.csv) include all 114,688 channels. Rank by descending occupancy with ties by channel index. In the long vector the first 1,343 channels cover 90% and 3,752 cover 99%. The [static control](../../bench/akita-opening-chain/results/qwen3-packet/carry-channels.csv) takes the set chosen on vfresh and uses it everywhere. With 4,096 slots this leaves 30,807 entries on shape1024. Using eight whole projection planes instead of individual channels leaves 166,323 entries even on vfresh. See the [alignment sweep](../../bench/akita-opening-chain/results/qwen3-packet/carry-tiles.csv).

A time-invariant mapping selected per proof would preserve separability of the endpoint. Eight additional planes would fit inside the current 512-plane stack. Pack one list per projection with a 16-bit local index and include both counts in the existing header. On vfresh that would replace 2,853,798 bytes by 448+2×7,089 = 14,626 bytes in this section. This differs from the simple global index costs in the alignment sweep. An actual implementation must handle arbitrary channel support, pay for the selected columns, preserve the exact Y low digit test and authenticate the upper digit before integer use. The [counting experiment](../../bench/akita-opening-chain/research/qwen3-packet/carries.py) alone answers none of these performance or lift questions.
