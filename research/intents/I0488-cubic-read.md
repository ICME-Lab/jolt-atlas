---
id: I0488
from: [I0001, I0146, I0154, I0425, I0432, I0443, I0453, I0454, I0457, I0458, I0459, I0487, O0170, O0179, O0181, O0200, E03462, E03463, E03464, E03470, E03473, E03474]
keywords: [SwiGLU, SiLU, polynomial activation, cubic time fold, row energy, fourth moment, virtual channel, calibrated model]
---

# Can a calibrated cubic remove a useful fraction of the hidden witnesses?

[Exact matching on a normalized domain](I0487-cubic-circle.md) fails even with arbitrary cubic coefficients. [The earlier bilinear fit](../observations/O0181-channel-gram.md) leaves a distributional question. A registered channel with score U(a+bG+cG²) needs only Gate and Up linear reads of the normalized input. It eliminates that channel's activation source and table occurrence. Its contribution still enters the same Down sum and the only output rounding. Keep every position and every other channel. Fit and register a new deterministic model before proving a request.

SiLU(g) = g/2 + g(σ(g)−1/2). This suggests b=1/2 and an even correction. For each channel fit a and c to the original product with actual Up weights implicit in least squares. An additional term UG(p·H) lets the curvature change along other directions. Taking p from the Up column and a few fixed coordinate axes keeps the extra dense projections small. Account for all new coefficients, any shared side reads, routing, prover work and verifier reads. [O0201](../observations/O0201-cubic-read.md) compares real versions before charging integer precision.

## Common input and bounded integer semantics

In [F3321–F3322](../Akita/CubicRead.lean) an independent linear combination of two square checks can be folded into the cubic time polynomial when they have the same time weights. Bind the energies first. With a random time equality point and independent block weights the same U and G occur at the terminal, each a registered read against one projected input. A different upstream row weighting needs an explicit additional term or another reduction. Prove all reads and any regrouping of the permanent model. Include the degree and number of claims in the soundness analysis.

For integer projection bounds mⱼ on a group with Σmⱼ² below the field modulus, the nonnegative row energy equals its canonical representative. Use disjoint groups, with zero padding if needed. Compute Sᵤ=ΣU², Sg=ΣG² and J=Σ groups (Σ group G²)². The last sum can be evaluated in wide verifier arithmetic. No integer lift for G⁴ is needed. By [F3323–F3326](../Akita/CubicRead.lean), bound the absolute cubic contribution to a Down output with registered coefficients dⱼ by the sum of ceilings of

    max |d a| √(Sᵤ n),   max |d b| √(Sᵤ Sg),   max |d c| √(Sᵤ J).

A finer partition reduces the last bound. It costs more authenticated scalars. Account for the retained channels, adjusted shifts, state and remainder before lifting the total. See the [axiom audit](../../bench/akita-opening-chain/results/cubic-read/axioms.log). No bound here certifies a complete model or its quality.

## Open choices

For a denominator 2^r use a registered Gate scale near √(2^r |c|), then one signed unit of curvature. Compare a fixed Gate scale with an explicit curvature coefficient, cheaper univariate labels and an exact finite-field arithmetic variant. Validate peak displacements, full fixed-prefix logits and capability before using local RMS error as evidence for any quality threshold. Compare the new sum-check and model costs with the saved lookup and source work.
