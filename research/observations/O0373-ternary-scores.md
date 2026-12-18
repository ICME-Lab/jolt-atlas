---
id: O0373
from: [I0705, I0706, I0708, I0709, I0711, F5134, F5191, F5220, F5250, F5262, F5273, E05033, E05076, E05077]
keywords: [synthetic controls, paired gains, balanced ternary, dense jumps, guard, one zero coordinate]
---

# Comparing the two projections on a full synthetic group

Run `python3 -B analysis/transfer/paired_scores.py` from the research directory. The [integer control](../analysis/transfer/paired_scores.py) repeats four rows in the order below to fill 8191 positions. It works with signed integer inputs, exact divisions and arithmetic modulo 18446744073709551557. The seed for shuffling labels and generating the two dense points is 5273. Every row has 1024 cells and radius 8192.

| Current d | Changes from the current to the prior nearest vector | e | g | Minimum single-coordinate loss at prior | Σh² | Plan (c,r) |
|---:|---:|---:|---:|---:|---:|---:|
| 800000000 | 0 | 0 | 134217727 | 799999487 | 67108864 | (36619,9676) |
| 799999999 | 0 | 0 | 134217727 | 799983614 | 67108864 | (36618,16957) |
| 17072575 | 1024 | 134089213 | 1 | 130 | 66847231 | (777,11417) |
| 800000001 | 1023 | 133958144 | 1 | 2 | 66847232 | (36620,2395) |

The first two rows use X=dh, at signed 256 and one 8192 with 1023 zeros respectively. The third uses 255 copies of 254, three of 255 and 766 of 256 for h. At a=d−1 take X=a(2h+1)/2+65. In the last row h has 512 copies each of 255 and 256. Take offset +1 except for two cells at 256 where the offsets are +3 and −1027. The diagnostic loss is the minimum of a−|2(X−ak)| at the nearest k. Each of the last two prior scores is only 2. The script checks the exact rational optimum certificate, the current and prior words and low tails, a joint three-word encoding for (e,g), the fixed guard 1071671296 and its group cap 4294471680.

The 16382 chosen ternary endpoints had degree counts 5293, 5796, 5293 for degrees 9, 10, 11. The centre adds one more at degree 10. All 25653 full labels stayed distinct after omitting the first symbol.

| Draw | Boolean zero coefficients out of 16383 | Ternary zero coefficients out of 16383 |
|---|---:|---:|
| Seeded nonzero letters | 0 | 0 |
| First coordinate replaced by zero | 4096 | 7635 |
| All ones | 16382 | 0 |

Both tests gave zero on the intended data at all three draws. With residuals (17i+3,7i−14) and pooled discrepancy 11, each test agreed with its own diagonal expansion and gave a nonzero result. The two methods assign different weights. A zero coefficient makes a single error there invisible at that point. A dense error can cancel even with all coefficients nonzero. The three draws illustrate particular cases and provide no estimate of average risk. There are only four distinct templates and no model-quality, timing or cryptographic measurements.
