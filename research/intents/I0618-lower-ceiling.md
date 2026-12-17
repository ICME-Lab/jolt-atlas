---
id: I0618
from: [I0001, I0485, I0486, I0591, I0614, I0615, F3304, F3951, F3952, F4171, F4180, F4181, F4183, O0294, O0321, E04392, E04406]
keywords: [one-sided comparison, score ceiling, threshold shift, tied vocabulary, weighted interval, signed displacement, upper tail, outsider, lower tail]
---

# Which ceiling makes the exact winner cheap to certify?

For a fixed last leader, the exact ranking supplies an upper bound on every unreported score. It need not equal the ceiling used to certify the easy comparisons. On the aligned 4B Q11 example in [the full embedding screen](../observations/O0321-tied-scale.md), almost all words fall in the positive tail. On many top-twenty examples essentially all the cost is in the negative tail. Can one choose the ceiling and scale jointly using only one more public scalar per prediction?

Write F = floor(T/s) and pᵢ = Wᵢ·C + eRᵢ. Allow L in [min(F,0), F] and test the signed displacement L−pᵢ. Recover a negative outsider's exact score as before. The strict sufficient comparison still uses the same half-up bin and exact leaders, including the tie rule. The scale, C, norm, distance and L must bind before a challenge. A change to L should only change the scalar multiplied by the vocabulary sum at the projection endpoint.

For fixed C and e, minimize 5 times the count of pᵢ ≤ L−65,536 plus 13 times the count of pᵢ > L. Subtract eight bytes per known leader. Include ties and use both endpoints as controls. Compare the public ceiling on the same candidate steps, and also on a larger step panel. A ceiling that removes far positive edits may produce new exact outsiders. It cannot remove an existing negative edge at fixed step. Charge additional header bits before interpreting any net benefit. Is further work best directed at this choice or at the error term common to all coarse scores?
