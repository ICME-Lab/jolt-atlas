---
id: O0212
from: [I0278, I0435, I0436, I0500, I0502, F1885, F1890, F3394, F3395, F3396, F3397, F3398, O0117, O0165, O0211, E03547, E03548, E03549, E03550, E03551]
keywords: [r20, common mass, attention, triangular block, shifted center, threshold, range occurrences, slack]
---

# Very short slacks on a modest zero plateau

The [r20 reference](../../bench/akita-opening-chain/results/common-quality/fixtures.csv) includes Q, K and the exponential table for the complete 1024-position prefix at WikiText offset 100000. Reconstruct all 235,110,400 causal sites and both label sums. The largest shifted address is 107,052. The largest query and key squared norms are 563,363 and 727,963. There are 26,983,014 zero current labels before the anchor adjustment, or 11.477% of all sites. In 175,727,465 other sites the two neighboring labels are identical and positive.

Only 6,198 sites have zero current label and nonzero predecessor. Excluding every such predecessor leaves 21 of 458,752 rows short by one. In the lower-bound variant revert those 21 rows to the full two-column threshold. Never discard a prefix position or an output.

| Full history | Selected blocks | Omitted table sites | Slacks ≥65536 at maximum | At first success | Remaining occurrences including slacks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both columns, dyadic | 6,479,229 | 17,238,988 | 6,347,088 | 279 | 224,350,920 |
| Both columns, runs | 6,412,989 | 21,279,929 | 6,161,498 | 59 | 220,243,519 |
| Lower bound, dyadic | 6,480,746 | 17,243,264 | 6,348,613 | 268 | 224,348,150 |
| Lower bound, runs | 6,414,472 | 21,285,231 | 6,162,842 | 53 | 220,239,694 |

[All centers selected](../../bench/akita-opening-chain/results/mass-tail/summary.csv) fit 16 bits. In the last row the raw map and 18-bit public center convention cost 49,980,608 bytes before selecting the wide slacks. Combining different sizes requires a selector or plan. A single ordinary range and a weighted lookup have different costs, and the moment read still uses the selected scores. The [per-head data](../../bench/akita-opening-chain/results/mass-tail/heads.csv) indicate that the eight heads with the most zeros averaged 69.78% current zeros. That choice is retrospective on one prefix.

This is an arithmetic and encoding screen. It does not measure a proof or predict other prompts. The [old Q10 result](O0117-triangular-cover.md) has different weights, denominator rules and histories.
