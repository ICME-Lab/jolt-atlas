---
id: I0561
from: [I0001, I0327, I0419, I0425, I0435, I0498, I0502, I0515, I0517, I0523, I0552, I0558, I0559, F2309, F2311, F2881, F2884, F2885, F2957, F2959, F2963, F3396, F3397, F3764, F3768, F3769, O0229, O0248, O0258, O0260, E03645, E03939, E03940]
keywords: [attention mass, signed byte, Qwen3-0.6B, discrete direction, update envelope, exact rescaling, causal prefix, common first token]
---

# Which precision actually costs another witness on the short direction?

The [short grids](../observations/O0260-grid-prefix.md) share a strong change and a higher loss than [once24](../observations/O0258-short-prefix.md). They already multiply the exact prefix by four before taking its direction. Exploit that scale directly.

Represent the prefix in units 2²⁴ per Q10, keeping the prime ladder and initial embedding adjustment. At attention mass 2ᵖ for p in {10,11,12}, add 2^(12−p) times the unrounded Q12 O projection on the weighted V. Add four times the old FFN result. For p=10 this is an exact change of coordinates. At all three masses the registered bounds for both updates are identical in these units. The attention table, shift, intermediate weight bounds, actual changes in d, window and support must still be counted.

Isolate one initial token across the five original arms. Compare all supplied continuations on increased masses and on the less expensive coefficient controls. Measure changes relative to the corresponding p=10 arms and to the common reference. Preserve the stop and every target. These controls do not replace task evaluation or an Akita proof.

## Connect the saturation behavior to the proof

A [bounded Q/K vector](I0562-head-directory.md) with the g26 gains, Q8 phase and the correct positive divisor has a pre-round radius at most 1660 by the [head estimate](I0425-head-budget.md). It requires gain magnitudes at most 4668, phase norm at most 257, 128 channels, the floor-root upper inequality and divisor at least 128 times that root. Rounding gives 1666. Every score is bounded by 2775556 in magnitude. For any nonempty live row extend the registered nonnegative antitone e to negative integers by A+1 and to large positives by zero. At p=10,11,12 require e(g)=0 for g≥32767. The first passing shift exists between the peak score and that score plus 32768. Every true address is then at most 5583880. This also justifies clipping far outside the 17-bit label table in the evaluator, provided the predecessor at the saturated entry is zero.

Use the [exact displacement](I0327-direct-gaps.md) for g=c−s with T=32768 and L=98304. Bind d=0 by default and an exception list for the remaining sites. Require 0≤d≤5583880, a checked virtual x=c−s−d in [0,131072), and zero predecessor e(x−1) on every displaced site. An authenticated zero sum over the list suffices with nonnegative bounded terms by F2311. Checking only the current zero can leave a positive predecessor at its boundary. Alternatively use a [lower bound](I0502-mass-tail.md) with deliberately omitted terms. Only charge a lower bound where sufficient.

The common field shift lifts by comparing s+x+d at all sites to its value at one live site. The two column sums then impose the unique true shift. Under K=1 the retained labels plus the diagonal residual yield nonnegative mass exactly A, including a one-token row. With at most 4096 live keys and A≤4096, either column sum is at most 4096·4097, before any batch combination. Check the signed crossing slacks, denominator and mask including inactive keys, exponent dictionary and all field openings. The public fallback can disclose rare positions. Keep its size and any private alternative explicit.

[F3795–F3801](../Akita/MassIsolation.lean) and the [axiom audit](../../bench/akita-opening-chain/results/mass-isolation/axioms.log) give the bounded head, passing shift, exact displacement, restoration of the true labels and common projection bound under the stated hypotheses. The registration, range tests, mass-sum lifts and proof reductions remain separate.

[O0263](../observations/O0263-mass-isolation.md) restores the strong predictions on all tested grids. The p=12 trim control keeps a similar conditional fit to once24. small61p12 needs no byte adjustment on the panel and still has higher target loss than once24. Compare proof work and capabilities separately.
