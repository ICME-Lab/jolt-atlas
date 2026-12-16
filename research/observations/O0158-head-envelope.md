---
id: O0158
from: [I0392, I0406, I0425, I0428, I0429, F2922, F2924, F2927, F2928, F2929, F2930, F2931, O0146, O0155, E02987, E02988, E02991, E02993]
keywords: [Qwen4-35B-A3B, Qwen3.5-9B, BF16, RMS energy, partial RoPE, quantization, gain rounding, integer optimum]
---

# A much tighter bound leaves little opportunity in the last few gain bits

Keep the six-unit schedules and both direct alphabets of [O0155](O0155-plain-gains.md). Use the same BF16 Q and K gain slices at every ordinary attention layer of the two hybrid models. Include all 192 unrotated channels together. The single RMS energy bound of [I0429](../intents/I0429-head-envelope.md) permits exact optimization of one joint upper bound at each layer.

The entries are [means over layers](../../bench/akita-opening-chain/results/head-envelope/summary.csv) in exponent units. The first column of results uses the old sum of individual bounds on the scalar fit. The next four columns all evaluate the same shared-energy bound. The last one minimizes it.

| Model | Bits | Scalar sum on fit | Q8 | Q16 | Scalar fit | Head optimum |
|---|---:|---:|---:|---:|---:|---:|
| 9B | 16 | 62.946 | 4.766530 | 4.681580 | 4.681286805 | 4.681286805 |
| 9B | 17 | 43.854 | 3.294499 | 3.233988 | 3.233782015 | 3.233782012 |
| 35B | 16 | 52.534 | 3.952865 | 3.883919 | 3.883664029 | 3.883664019 |
| 35B | 17 | 36.618 | 2.734428 | 2.688110 | 2.687931905 | 2.687931878 |

The [cuts](../../bench/akita-opening-chain/results/head-envelope/cuts.csv) have s≥1463337, T≤9591 and R≤10067. The sweep retains 98910 events from 1902517 candidate pairs and visits 37895 complete thresholds. The [implementation](../../bench/akita-opening-chain/research/head-envelope/README.md) checks 72 small two-coordinate boxes by exhaustive enumeration and verifies all 36 frozen scalar fit digests and the gap limits.

The 35B optimum at 17 bits averages 0.000000366 in diagonal error, 2.640178 in linear rounding terms and 0.047754 in rounding cross terms. It even has slightly higher relative coefficient product error than the scalar fit. The improvement of roughly 2.7·10⁻⁸ is specific to this upper bound. Refining that optimizer further is unlikely to help this criterion. The considerable change from the old scalar sum is a stronger analysis of identical codes. It does not show smaller realized model error. The input distribution, rotated coordinates, downstream logic, router and indexer behavior and task quality remain open.
