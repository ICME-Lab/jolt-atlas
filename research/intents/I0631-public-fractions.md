---
id: I0631
from: [I0001, I0172, I0220, I0289, I0437, I0616, I0626, I0630, F2979, F2980, F2981, O0322, O0329, O0334, E04493, E04495]
keywords: [public Cauchy column, rational sum, mixed poles, equality weight, fraction tree, GKR, histogram terminal, verification time, interval cover]
---

# Can one public fraction tree amortize the larger alphabet?

The [direct verifier](I0616-rational-runs.md) checks 25 public multilinear evaluations of the same column formula. The [new cover](I0630-gate-cover.md) may force millions of additional denominators. Revisit the [old fraction tree](I0220-direct-bins.md) after the current product reduction. All 25 components share a single low point r. A second late opening is unnecessary if the added calculation uses only public values.

## Order of checks

Keep the existing histogram and its single Akita terminal. After absorbing every claimed column value Bᵢ, sample independent tags tᵢ. Let xᵢⱼ be a live public key and Lᵢⱼ its exact mixed label. Put χ=eq(r). Require

    Σᵢ tᵢ Bᵢ − Σᵢⱼ tᵢχⱼ Lᵢⱼ
      = η Σᵢⱼ tᵢχⱼ (c−xᵢⱼ) / ((a−xᵢⱼ)(b−xᵢⱼ)).

The right side uses the same poles and coefficient as the just completed reduction. Use one [mixed tree](I0437-mixed-poles.md) for the right side with 18 low variables and 5 block variables. Pad to 32 blocks using zero keys and zero weights beyond the end. Reject any pole in the table even when the tag, weight or η vanishes. Zero is a live key of the dense alphabet. Padding with that key adds no new exclusion.

## Terminal from two short public columns

At a final tree point s the key read uses low equality weights and weighted integer ranks. A dense interval needs two prefix differences, one with the position multiplier. Each public sparse block gives a translated consecutive run. A truncated product of the two low equality vectors and one dot product over the high tags give the weight evaluation, including incomplete blocks. Compute the left label sum directly via runs and the same interval technique, respecting both signed plateaus and the mass table. The public labels at the original r cannot be replaced by the label of an interpolated key.

Isolate the cost of a fixed false vector passing the extra projection from the cost of a false tree claim. Keep the draw identities, challenge owners, degree accounting and additional packet elements explicit. Compare direct and tree readers on the same dictionary. Account for the extra GPU reads, launches, scratch space and the larger proof, even where they outweigh a reader saving.
