---
id: I0641
from: [I0001, I0170, I0216, I0437, I0575, I0599, I0630, I0631, I0638, I0639, I0640, O0340, O0346, F0945, F3853, F4294, F4295, F4296, F4355, F4358, F4380, E04604, E04605, E04606]
keywords: [weighted lookup, deferred sumcheck, fraction tree, rational column, histogram, verifier time, padding, shared tree]
---

# Can a rational column fit in the original occurrence trees?

The [public tree](I0631-public-fractions.md) reduced the cost of reading a mixed rational column at the price of a new tree. The [larger trees](I0638-mixed-slabs.md) now have millions of vacant leaves. The [delayed matrix terms](I0640-matrix-terminal.md) suggest a way to put the rational reads there even though the histogram point is unknown when the current device computes the trees.

## Delay the entire occurrence sum

Fix both poles a,b, the mixture c, every original key and weight, every dictionary key and both label and histogram tables before the relevant coins. Keep the label total V bound with the late histogram. Write f(x)=(c−x)/((a−x)(b−x)) for the mixed rational column. Let K denote its weighted sum over occurrences. It is a mathematical value determined by the fixed sources. Do not let the author choose it.

Draw η as before. First apply the 18 quadratic rounds to the histogram times the column L+ηf. Start the transmitted computation at V. The untransmitted initial correction ηK acquires coefficient θ, the all-ones equality weight at the new point r. Denote the resulting uncorrected claim by G. Bind both endpoint vectors A,B and all the late signed limbs. Require the usual reconstruction of A. Draw independent tags tᵢ for the column components only now.

## One test and one family of trees

Write Lᵢ and Rᵢ for the evaluations of label and probe on block i at r. Use the following equation.

    A·B − G + Σᵢ tᵢ (Bᵢ − Lᵢ) = η (θ K + Σᵢ tᵢ Rᵢ).

The affine test requires one unit for any false fixed component. With true B a false endpoint fails deterministically. Zero coordinates and η=0 require no division. Every used denominator remains subject to a nonzero check. For a true root the right side uses the same fractional sum at sites of two kinds. Original weights acquire θ. Dictionary sites have weight tᵢ eq(r,j), key xᵢⱼ and no additional factor. The nonzero test and the reduction of a false root have separate costs.

Use consecutive blocks aligned to 2^18 in the remaining space. Respect the gap offset, inactive entries, power-of-two padding and per-slab weights at the final terminal. Compute public runs and label sums with the earlier formulas. Private linear parts would need an independent trace discharge. Check the capacity at all seven heights before choosing a short-input path. Compare device and reader cost with direct calculation at identical inference and policy.
