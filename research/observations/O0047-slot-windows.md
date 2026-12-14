---
id: O0047
from: [I0168, I0170, I0183, I0189, O0031, O0046]
keywords: [Qwen3-0.6B, sparse high words, time windows, channel directory, bitmap, Blosc, residual differences]
---

# A shorter time window reduces high-word capacity but increases directory traffic after compression

[The scan](../../bench/akita-opening-chain/research/causal/slot_windows.py) compared W = 1, 2, 4, 8, 16 and 32 on the eight archived high lists from [O0031](O0031-channel-slots.md). It restored each full channel bitmap, window mask and nonzero time and channel address. Only successive residual inputs with both slots present contribute a difference slot. The table counts three scale vectors at each of 57 stages in the physical capacity. It excludes them from the signed range. It does not reserve exceptional carry slots. Each polynomial has 1,024 times the original height in words.

| Case | Full slots | Quarter slots | Quarter differences | Minimum widths, full to quarter | Range depth, full to quarter | Quarter directory B |
|---|---:|---:|---:|---:|---:|---:|
| p54 | 7,139 | 15,004 | 2,426 | 8 to 4 | 20 to 19 | 8,722 |
| p54-jp | 5,622 | 7,723 | 1,694 | 6 to 3 | 19 to 18 | 7,329 |
| p216 | 8,407 | 19,010 | 3,002 | 9 to 5 | 22 to 21 | 9,835 |
| wiki00 | 17,617 | 44,285 | 9,579 | 18 to 11 | 25 to 24 | 15,773 |
| p1001 | 12,758 | 30,057 | 6,207 | 13 to 8 | 24 to 24 | 13,040 |
| wiki23 | 17,107 | 42,913 | 8,040 | 17 to 11 | 25 to 24 | 15,339 |
| p1024 | 8,492 | 19,372 | 3,183 | 9 to 5 | 24 to 23 | 9,923 |
| pmax | 12,758 | 30,057 | 6,207 | 13 to 8 | 24 to 24 | 13,040 |

The [counts and frame sizes](../../bench/akita-opening-chain/results/slot-windows/windows.csv) separate two effects on p1001. The three-level byte hierarchy alone shrinks the 68,352-byte directory to 6,661 bytes. Quarter windows then add 6,379 bytes. In independent Blosc frames with byte shuffle the sizes are 5,211, 4,998 and 9,167 bytes respectively. Transport of a complete packet can differ from the sum of independent frames.

On p1001 the high table uses 7,694,592 live words instead of 13,064,192. Its combined absolute and difference test still exceeds 2²³ words. A single common range size for all 1,024-row examples could shrink one level because the largest case changes. The measured occupancies are lower bounds on the capacity needed for these particular encodings. They do not guarantee that a fixed smaller schedule accepts every inference. The number of per-slot coefficients and the disclosed detail of the time support both increase.
