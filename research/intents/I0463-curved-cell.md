---
id: I0463
from: [I0147, I0268, I0432, I0443, I0446, I0447, I0448, I0449, I0452, I0459, I0460, F1749, F3039, F3049, F3050, F3060, O0005, O0169, O0181, O0182, E03273, E03274, E03275, E03277, E03278, E03281, E03289, E03290, E03291, E03292]
keywords: [residual fusion, RMSNorm, signed quantizer, quadratic threshold, innovation, radius crossing, virtual range, Akita]
---

# Can one pair of range tests certify both a normalized code and its rounding?

The [old layout](I0147-residual-product.md) carries an intermediate state, its normalized row and sparse corrections. [Testing divisibility](I0460-row-divisibility.md) only pays if the replacement really removes data. Instead consider changing the arithmetic. For Q10 X with a Q12 output projection, use Y=4096X+Oraw directly as the input to a normalization. At v16 the next block state would be round((2²⁰Y+Downraw)/2³²). The intermediate state is virtual. Price the two reads of Y, the range checks, the wider update and the new activation distribution.

## A shifted interval

For a fixed integer predictor A, a positive integer d and input x=cY use

    tri(j)=j(j−1)/2
    T(h)=dh−floor(d/2)+tri(h−A)
    T(h) ≤ x < T(h+1).

Its width is d+h−A. The half-open rule determines at most one signed h because any passing interval lies on the strictly increasing branch. Its displacement from linear rounding depends on the square of h−A. A can be zero or a previously authenticated integer. Changing the predictor during the current sweep would invalidate the pivot argument.

Let B=65536 and require |h−A|≤L≤16384, L<d≤2²⁵. Choose

    C = max(0,ceil((d−B+L)/2047)),    D = d−2047C
    u = x−T(h)−Ck,    v = u+B−D−(h−A).

Test both u,v in [0,B). Omit k if C=0, otherwise take an integer in [0,2047]. The difference gives h=u−v+B−D+A before any trust in its own encoding. A first loose integer bound permits an energy check, after which the tighter bounds still have to follow. Since C≤D+h−A≤B, intervals from neighboring k overlap. Their union is exact. The [integer and field results](../Akita/CurvedCell.lean) and [axiom checks](../../bench/akita-opening-chain/results/curved-cell/axioms.log) cover the local conditions. The quadratic costs an additional product or joint reduction with the energy. The linear rule needs an independent bound on h in this layout.

## Row selection

Adapt the [recurrent crossing](I0446-radius-crossing.md) to 1024 channels and a stabilizer. Use one-coordinate steps from d to d−1, a fixed channel order and the last row below or at the squared budget. If the minimum scale passes, return the codes there. The width of the one-step pivot interval follows from the vertical difference of adjacent thresholds. With e=1 for even d and zero otherwise, use h+1−e on an upward jump and −h+e on a downward jump. Each nonempty interval implies the correct sign. This can also distinguish a step out of zero. The numerical comparison tests these formulas. F3171–F3179 alone do not prove the complete crossing, energy lift or layer linkage.

## Current assessment

In the [frozen comparison](../observations/O0183-curved-cell.md), the ordinary linear crossing is more accurate. Keep this quadratic option on hold. Reconsider it where a material saving from eliminating a code range remains, a low-error predictor is already present and full-model quality can be tested.

[Exact wide moments](I0520-wide-gram.md) now give an alternative to sweeping the pivot. A cheap signed cap on H changes the case for the quadratic cell. The open question is whether the wide proof can be compressed enough to justify the altered normalization and residual state.

[A discrete quadratic envelope](I0521-discrete-radius.md) preserves the linear cell and fixes the common divisor. The [first carry comparison](../observations/O0234-discrete-radius.md) favors using every bit of the raw prefix over storing the rounded direction at each stage.
