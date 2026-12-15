---
id: I0216
from: [I0001, I0152, I0154, I0156, I0167, I0175, I0179, I0181, I0186, I0187, I0195, I0199, I0201, I0202, I0205, I0207, I0208, I0209, I0215, F1032, F1035, F1316, F1318, F1334, F1416, F1417, F1418, F1439, F1460, F1466, O0062, O0065, O0067]
keywords: [product comparison, independent shifts, parallel repetition, fraction tree, multilinear interpolation, shared leaf, public correction, Akita]
---

# Can two independent comparison points share the expensive last level?

[The trial-count floor](I0207-guard-budget.md) concerns the original degree at one point. Consider two independent points sampled after the same witnesses, counts, statement and relevant claims have been fixed. The early vector contains two copies of all shifts. The late vector contains two independent slope and pole tuples, after one table and one claimed value. Both equations have to hold at their own roots. Conjugation of the same extension element is insufficient. The argument squares only the fixed comparison term. The reductions which make the roots genuine and authentication of the common sources are distinct obligations.

Take the [grand product](https://xn--2-umb.com/24/multi-lookup/) and the [fraction merge](https://opencryptology.org/2023/1284) with an extra Boolean axis indexing the points. Commit both vectors of roots to the transcript before choosing their multilinear projection. Keep that axis in the upper sumchecks. Use a common challenge for each weighted transition and respect the old sibling slots. One option puts the extra bit highest in physical order. An alternative moves the bit immediately after the previous sibling bit for the larger reductions.

## At the bottom

At copy c, let both children be the original keys subtracted from their respective shifts. The two affine functions of c have public slopes. The secant of their product equals their product at the interpolated shifts plus t(1−t) times the two slopes' product. This is a field difference, without a sign assumption. Compute its multilinear evaluation over the other axes and subtract it from both entering sibling values. Test whether this gives the ordinary final level with unchanged keys and no copy coordinate. In particular the correction may be a sum of squares of shift differences with multilinear weights. Squaring a weighted sum can change it.

For fractions allow public differences of both numerators and denominators. Track the two cross terms in the new numerator and the product term in the new denominator. If the old leaves have a common additive weight plus the slope and a common key under the pole, do their corrected siblings give the original terminal reads with interpolated slopes and pole? Check the use of high coordinates, masks on padded cells and the decision to retain each old child pair.

Compare the work, messages and storage with [windowing](I0210-split-checks.md). Keep the model and every original digit under the same Akita commitment. Reusing the test point for a new witness, or picking new bins after the draw, breaks the fixed-discrepancy premise.

## Conditional result

[F1468–F1482](../Akita/TwoPoints.lean) cover the independent pair, the bilinear corrections at both kinds of leaf, the two sibling slots and the count schedule. [Axiom inspection](../../bench/akita-opening-chain/results/two-points/axioms.log) found only standard foundations. For the original two large comparisons the initial bound per independent pair is at most 2⁻²⁰⁰ under the fixed-set hypothesis. The rest of the proof retains its own loss. [I0217](I0217-count-descent.md) tests the scalar identity at all sixteen count levels.
