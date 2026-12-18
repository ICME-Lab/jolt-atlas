---
id: I0675
from: [I0001, I0432, I0564, I0658, I0668, I0669, I0673, I0674, F1915, F3811, F3812, F4578, F4617, F4619, F4621, F4630, O0358, E04763, E04764]
keywords: [integer error allocation, accumulator-aware quantization, top-k sum, activation cap, storage ceiling, additive distortion, optimal clipping]
---

# How much aggregate error buys a smaller accumulator?

A bound on the error of a weighted sum can admit useful choices excluded by small per-weight intervals. Start from a nonnegative integer target p, optionally after choosing an origin. Split p=z+e into a stored code 0≤z≤b and a discarded error e≥0 on the same grid. Require x·z≤H and x·e≤E for all nonnegative integer x with Σx=M and xᵢ≤h. Equal caps are important. The entire top-k problem corresponds to h=1 and M=k. Allow arbitrary positive mass up to total capacity.

[The earlier repair problem](I0564-vocabulary-repair.md) ranks savings by a cutoff. The [capped mass result](I0673-capped-mass.md) prices each worst case separately. Can the two prices be combined to eliminate every unknown coefficient from the feasibility problem? For a signed column, a split of this kind may be applied to the two signs separately if every partial sum of the error must also be bounded. A bound on the final sum alone may benefit from cancellation.

This first split discards some integer units in the same scale. A subsequent question is which parts persist if codes must be multiples of a coarser unit, for example when a dyadic target is quantized to a prescribed scale. Neither a coefficient error nor a single-layer additive error bound establishes language model quality.

## Result with signed intervals

[F4631–F4635](../Akita/ExcessSplit.lean) give a more general answer for the two upper bounds. Use any signed p and z with independent lᵢ≤zᵢ≤uᵢ and lᵢ≤uᵢ. No sign is imposed on p−z either. For any such box, existence of the desired z is equivalent to existence of two integer thresholds t,s passing the following test. Write y⁺=max(y,0), and let clipᵢ clamp to [lᵢ,uᵢ]. Set

    A = floor((H−Mt)/h),                  B = floor((E−Ms)/h)
    L = Σ (lᵢ−t)⁺,                        R = Σ (pᵢ−uᵢ−s)⁺
    C = Σ [clipᵢ(max(t,pᵢ−s)) − clipᵢ(t)].

The three tests are L≤A, R≤B and L+R+C≤A+B. The thresholds can be chosen among levels of the actual code and error columns by F4618. Thus the smallest and largest possible levels from the boxes suffice as finite search bounds. There is no need to enumerate code vectors.

For a construction take zᵢ=clipᵢ(t). Increase it by at most the indicated difference of clips. Over this entire interval each unit spent on code excess decreases error excess by one. Allocate a total min(A−L,C) such steps in any order. The common cap lets all steps cost one unit in the divided budgets. F4617 proves that every such integer total is attainable. With unequal caps, a step can cost more on some coordinates.

In particular when h=1, p≥0, l=0, u=p and t,s≥0, the test reduces to Mt≤H, Ms≤E and

    M(t+s) + Σ (pᵢ−t−s)⁺ ≤ H+E.

Here nonnegative thresholds suffice by attainment. For p=(1,1,1), M=2 and H=E=1 the only possible thresholds are zero and 3>2. Although every full sum is exactly 2, the required integer split is impossible. For p=(3,2,1), M=2, H=3 and E=2, t=s=1 works and z=(2,1,1) is one solution.

## Meaning of the error bound

For p≥0, 0≤z≤p implies that x·(p−z) is the absolute error and that both maxima also cover all submasks. For general signed p the theorem controls only the two stated upper bounds. Pairing independent choices for the positive and negative parts gives a sufficient signed construction using separate budgets. If cancellation on full outputs is allowed, this need not be optimal. To control an actual rounded output instead, [F4578](../Akita/CornerReads.lean) keeps the residue of the candidate numerator. A small error by itself need not preserve a rounding decision.
