---
id: I0714
from: [I0001, I0347, I0460, I0491, I0504, I0516, I0517, I0658, I0706, I0708, I0712, I0713, F3158, F3337, F3403, F3408, F3472, F5146, F5147, F5150, F5153, F5154, F5155, F5163, F5305, F5324, F5327, E03561, E04138, E05107, E05108, E05109]
keywords: [loose range, pooled energy, short projection, implicit direction, random subset, field lifting, conditional mass]
---

# Can two residual addresses suffice without any local direction range?

Fix the input and the two residual addresses before sampling. Their residual determines the current direction in the field. Recover only a loose integer bound initially, enough to lift the nearest-cell equation and preclude wrap in the aggregate energy. Could the same pooled guard then force the desired tight output radius?

The early [row divisibility](I0460-row-divisibility.md) and [loose range](I0491-short-rectangle.md) results motivate fresh short projections. The exact honest mass bound after the upper sign is 262656 per row. Compare independent binary coefficients with structured variants, including the integer work to compute honest answers and the cost of verifying the projection. Account for every range position. Treat a probability conditional on previously fixed data separately from any protocol-level security claim.

## Conditional lift

The [loose guard](../Akita/LooseGuard.lean) applies to the whole earlier scale interval. A charge below 2³² implies energy at most 4361814528 and absolute mass at most 2113409 by the integer chord at 2063. Those conditional bounds suffice for the upper score to lift. That equality recovers the actual radius before the previous proof of the second comparison is needed. The only raw shortness requirement on the scores is that the sum of unreduced charges is below P. For n rows the sufficient condition n·1024·B²<P works for an initial coordinate bound B. The source congruence also has to lift separately.

At n=40 even B=2·40·262656 fits. [The earlier filter](I0504-block-filter.md) gives exactly the conditional count required to test such a loose range. Before choosing the group size, check whether a modified residual layout can recover a small energy directly from the two slacks.
