---
id: O0206
from: [I0150, I0267, I0268, I0356, I0357, I0493, I0494, F3352, F3353, F3354, F3355, F3356, F3357, O0205, E03514, E03517, E03518, E03520]
keywords: [Q10 attention, row denominator, sparse selector, exact quotient, range check, rounding slack]
---

# Very few output channels require the other window

The [integer replay](../../bench/akita-opening-chain/research/sparse-mean/README.md) covers the same complete ten inputs as [O0205](O0205-rotary-rectangle.md). Check both field-independent integer keys and the projected numerator through the original value vector. Also test the last invalid, first valid, last valid and first invalid slack at the appropriate parity for all 129922 denominators from 127 through 130048.

There were 586292 nondefault choices among 485244928 channels, 0.1208%. Of 3790976 rows, 3411330 needed no exceptions. The even-scale option alone would use 1573978 exceptions. Dyadic windows use 96007328. Of all rows 2577452 have d≤361 and 3014634 have d≤512. These are thresholds for two alternative small-row methods in E03514. See the [denominator bands](../../bench/akita-opening-chain/results/sparse-mean/bands.csv) and [per-head counts](../../bench/akita-opening-chain/results/sparse-mean/heads.csv).

On p1001, 126459 positions require b=1 and 311255 require b=0. Only 68571 depart from the chosen row default. Replacing 117440512 mean slacks by 58720256 channel keys and 458752 row keys gives 59179008 ordinary occurrences. Combined with the earlier proposed counts including response words, the [total](../../bench/akita-opening-chain/results/sparse-mean/prices.csv) is 421450286 before norm rows, corrections, any V energy bounds and physical layout. A simple public description takes 784987 bytes, including 10 scale bits per row. It even exceeds the corresponding fixed-default description of 6239913 bits. Across the eight long cases the row-default format costs 778823 to 817155 bytes.

A smaller exception count need not give a shorter packet. The experiment checks numerical eligibility and cost formulas. It does not measure proving time, bind any private masks or establish that the extra disclosure is acceptable.
