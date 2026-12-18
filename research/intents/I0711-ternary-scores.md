---
id: I0711
from: [I0001, I0359, I0706, I0709, I0710, F5194, F5220, F5224, F5226, F5238, F5241, F5242, F5243, E05052, E05065]
keywords: [central trinomial coefficient, balanced ternary, dehomogenization, sharp degree, paired gains, normalization projection]
---

# Can balanced ternary labels attain the single-product bound?

Aim for an exact converse to [I0710](I0710-reflected-degree.md) over any field of characteristic different from two. Keep one product of linear forms per cell, avoid dividing by any random value and retain arbitrary group sizes. If feasible, transfer the bound to the [normalization packet](I0709-paired-scores.md) on the same fixed data.

## Exact answer

[F5260](../Akita/SharpProduct.lean) establishes

    A single separating product exists at degree ≤D
      ⇔ 2N+1≤T(D).

Here T(D) is the coefficient of xᴰ in (1+x+x²)ᴰ and N is the number of pairs. The lower bound covers every polynomial weighting in [I0710](I0710-reflected-degree.md). The construction needs at most D−1 variables. This is an upper bound on variable count. The exact total degree for 4477 through 12826 rows is eleven.

Take words of length D on 0,1,2 summing to D. Complement each letter by subtracting it from two. Keep the all-one centre. [F5244–F5246](../Akita/PairOrient.lean) select as many opposite pairs as needed and [F5247–F5250](../Akita/SignedMirror.lean) omit one letter. Its value is fixed by the others.

For each row, let A,B,C be the products of the variables assigned 2,0,1 respectively. The centre M=ABC is the same for all rows. Use

    α = CA(A+B)       β = −C(A+B)²
    αh(2y−h)+βk(2y−k)+Mh²
      = C(Ah−(A+B)k)((A+B)(2y−k)−Ah).

The translated endpoints are CA² and CB². They are [the two corresponding monomials](../Akita/TernaryProduct.lean). [F5253](../Akita/PowerTags.lean) recovers each coefficient separately. This proves formal detection, even if some evaluations have zero coordinates. C can be applied once after summing over the coordinates in a row.

## Fixed scale and output

[The weighted test](../Akita/WeightProjection.lean) and [its factorization](../Akita/TernaryGain.lean) preserve the equations of [I0709](I0709-paired-scores.md). [F5271–F5273](../Akita/TernaryProjection.lean) specialize to the normalization of 1024 integers with radius 8192, the specified input bounds, plans, separately checked ranges and a guard fixed before evaluation. The field has characteristic 18446744073709551557.

| Property for 8191 rows | Complementary Boolean | Balanced ternary |
|---|---:|---:|
| Evaluation variables | 14 | 10 |
| Total degree bound | 28 | 11 |
| Products of two input-dependent linear forms per cell | 1 | 1 |
| Upper bound on the fraction passing for fixed wrong scale or output | 28/∣S∣ | 11/∣S∣ |

The draw is uniform on the Cartesian power of one nonempty finite alphabet S. [O0373](../observations/O0373-ternary-scores.md) checks both constructions on the same group including dense changes. The two tests need not accept the same errors at particular points. The guarantees exclude adaptive choices and other parts of the proof. The variable products, scalar work, data reads and authentication still need accounting. The smaller degree gives no direct measure of GPU speed.

The common coefficient may allow an especially short implementation of the first channel folds. A separate question is whether allowing general linear forms in place of independent coordinate variables can lower the number of draws at fixed degree.
