---
id: I0716
from: [I0001, I0154, I0504, I0516, I0709, I0711, I0714, I0715, F0534, F0729, F0730, F0734, F0738, F0945, F3408, F3473, F5353, F5355, E05119, E05120, E05123, E05124, E05128]
keywords: [joint projection, product interpolation, adaptive short response, shared read, two draws, normalization gain]
---

# Can two gains and all short projections share a single product?

The [two comparisons](I0715-edge-energy.md) leave a loose integer bound to certify. Revisit [the product round](I0154-weighted-rounds.md). Interpolate the multiplicands between the endpoints h,2X−dh and k,2X−(d−1)k. Their difference product J(h−(d−1)J) involves a signed bit J=k−h and has a cheap integer sum.

Bind the input, addresses, comparison words and any offset before the draws. First draw support masks and independent row weights. Bind the short answers and one curvature. Then draw independent answer weights and the interpolation point. Can the weighted linear test of h be added to the second operand of the mixed product? Subtract the resulting linear correction on the jump table. Count all surviving choices with adaptive answers. Separate the cases of a wrong gain and a wrong short representation. Retain a deterministic option for the latter.

The target is a fixed-data finite count. A protocol also needs the correct statement, transcript order, range reductions and authenticated reads. Treat those costs and assumptions separately.

## Result

Write H=h, K=h+J, A=2X−dh and B=2X−(d−1)K. Use subscript τ for linear interpolation between the two endpoints. Fix the row data, a family of integer mask arrays, response range and field centers before the draws.

1. Draw independent row weights w and a support f. Bind short replies y and one field element T. Honestly T=Σᵢ wᵢ Σⱼ Jᵢⱼ(Hᵢⱼ−(dᵢ−1)Jᵢⱼ). It needs just signed additions and counts within each row.
2. Draw τ and independent response weights v. Let C be the transpose of the mask at v. Check

```text
Σᵢⱼ [Hτ (wᵢ Aτ + C) − τ C J] =
  (1−τ)⟨w,top⟩ + τ⟨w,bottom⟩ + τ(τ−1)T + ⟨v,y+center⟩ .
```

[The identity](../Akita/JointBlend.lean) uses one product per site and a linear correction on the existing jump data. The difference is a quadratic plus an independent linear form in v. [The count](../Akita/JointCount.lean) covers arbitrary curvature and short answers chosen using the entire first draw. For a fixed wrong gain, the row weights can hide it on at most 1/Q of choices. Outside that set, wrong replies miss with probability at most 1/Q at every τ. With correct replies a bad endpoint leaves at most two roots. If every gain is right but an output is wrong, [a missing representative](../Akita/EdgePair.lean) makes the support price applicable. The exact joint upper bound is

```text
max(3/Q, probability of fitting a bad support + 1/Q).
```

[The packet theorem](../Akita/EdgeTrial.lean) uses a base-field embedding in a finite evaluation field of size Q. The error is conditional on fully fixed data, the external input bounds, all required ranges, independent uniform draws, authenticated reads and evaluating the displayed equation correctly. It gives no numerical security level for an implementation. The [loose direction problem](I0714-loose-directions.md) now reduces to the finite support count, reply size and their evaluation cost. Reusing the same supports across groups could reduce that cost.
