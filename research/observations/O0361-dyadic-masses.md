---
id: O0361
from: [I0435, I0668, I0669, I0670, F4578, F4588, F4591, F4593, F4594, O0360, E04747, E04749, E04750, E04751]
keywords: [mass dependence, dyadic weights, residue extrema, rational threshold, counterexample, pair supports, exact rounding]
---

# Which masses keep the three columns exact?

Run `python3 -B analysis/transfer/dyadic_masses.py` in the research directory. [The check](../analysis/transfer/dyadic_masses.py) fixes exactly the R and W matrices of [O0360](O0360-dyadic-rows.md) and changes the total integer mass M. Inputs are all nonnegative integer rows x with sum M. Compare

    floor((ΣxᵢRᵢ+16M)/(32M))   and   floor((ΣxᵢWᵢ+4M)/(8M))

in each column. Thus both sides still round the weighted mean to quarters.

| Column | Masses with agreement on every row | Reachable remainders at M=8 | Extrema of the fine test at M=8 |
|---|---|---:|---|
| 1 | 1, 2, 4, 7, 8 | 47 | 0 to 255 |
| 2 | 1, 2, 3, 4, 7, 8 | 64 | 0 to 254 |
| 3 | 1, 2, 4, 8 | 63 | 0 to 255 |

The joint answer is exactly {1,2,4,8}. The finite computation uses [extrema by residue](../intents/I0670-residue-extrema.md) with D=8M, H=4, symbol weights Wᵢ+4 and signed errors Rᵢ−4Wᵢ. At M=8 the extrema agree with enumeration of all 165 rows.

## Why the listed sets cover all positive masses

Move a fraction z of mass from a starting coordinate to an ending coordinate, using coordinates numbered from one. For each column the two specified thresholds disagree throughout the indicated half-open segment. The interval starts at the earlier crossing, which already passes because the convention is floor after adding half.

| Column | Move | Output threshold | Fractions z giving a disagreement | Sufficient M |
|---|---|---:|---|---:|
| 1 | 3 to 2 | −3 | [9/229,3/58) | 81 |
| 2 | 2 to 1 | 3 | [203/206,1) | 69 |
| 3 | 3 to 1 | −3 | [1/14,11/116) | 43 |

For any interval [a,b) here, if M(b−a)≥1 then z=ceil(Ma)/M belongs to it. This excludes every M at or above the stated bound with no enumeration of larger masses. The program checks all positive masses up to and including the bound independently using the exact recurrence.

Pair checks alone can miss a failure for smaller M. At mass three in column three every such pair passes, but the row (1,1,1,0) gives −2/96 and 0/24 before floor, with outputs −1 and 0. These results concern one fixed quantizer. Another choice of weights, a tighter domain or a tolerated output error changes the question.
