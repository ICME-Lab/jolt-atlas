---
id: I0407
from: [I0038, I0053, I0265, I0266, I0306, I0310, I0311, I0402, I0406, F2156, E02814, E02815, E02816, E02817, E02818, E02819, E02820]
keywords: [Akita, BF16, signed digit, radix 24, quantization, marginal allocation, Lipschitz residual]
---

# How much squared error can one more signed digit unit remove?

Choose a scale 2^q. Each original weight w gives a real target x = 2^q w, without a prior rounding. Pay |a| + |b| + |c| to use the integer a + 24b + 576c. Each unit contributes at most twelve to an inner coefficient in the [digit convolution](I0306-digit-axis.md) with fourteen public digits of magnitude at most twelve. The resulting budget is shared across a row of a low-column block. Each element can draw a different share. A dot product can still have one denominator. No per-element scale or length needs to be looked up at inference time.

Start at r₀ = |x|. Repeatedly map r to its distance T(r) from {0, 1, 24, 576}. Crossing zero changes the sign of the remaining target. Following the signed choices constructs a code of mass at most n with error rₙ. Since distance to a set is nonexpansive and zero is available,

    0 ≤ rₙ₊₁ − rₙ₊₂ ≤ rₙ − rₙ₊₁.

Multiplying by the consecutive sums gives decreasing squared-error gains. For every integer z with Tⁿ(|z|) = 0 the same nonexpansiveness implies rₙ ≤ |x − z|. For an exact optimizer it remains to prove this zero property for every affordable z. Diminishing gains by themselves cannot justify it. For example with units 1, 4, 10 and target 8, the nearest step leaves 2 and the next leaves 1, even though 4 + 4 is exact.

The [total integer cost FIR problem](https://www.microsoft.com/en-us/research/publication/quantization-of-fir-filters-under-a-total-integer-cost-constraint/) and [marginal allocation](https://business.columbia.edu/sites/default/files-efs/pubfiles/4071/federgruen_greedy_procedure.pdf) are precedents. Our objective uses the actual sum of absolute digits in finitely many places. Counting nonzero places would charge a digit 12 as one unit and could violate the bound.

[F2719–F2723](../Akita/GreedyRadius.lean) and [axioms](../../bench/akita-opening-chain/results/greedy-radius/axioms.log) cover attainability, the conditional lower bound and diminishing gains. [Model quality](I0406-bf16-quality.md) needs independent evidence.
