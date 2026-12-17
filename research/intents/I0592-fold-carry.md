---
id: I0592
from: [I0152, I0154, I0178, I0198, I0199, I0588, I0589, F0721, F0722, F0724, F0725, F0733, F3930, F3941, O0294, E00261, E01743]
keywords: [GKR, CUDA, one endpoint, normalized claim, mixed fractions, register reuse, equality suffix, kernel fusion]
---

# Can a fold supply the next cubic while the new values are in registers?

The range and lookup stages of [the device execution](../observations/O0294-readout-grid.md) occupy about 529 ms of the large greedy replay. The first message already uses [inherited endpoints](I0589-device-endpoints.md). Every later message currently scans both endpoints and curvature. A separate kernel loads the same pairs again to fold them.

Apply the [weighted recurrence](I0154-weighted-rounds.md) internally with the original three transmitted coefficients. Carry the unscaled quadratic evaluated at the last draw. At the next equality coordinate x this is (1−x)A+xB. Recover B from A when x is nonzero. If x vanishes, read B and use the carry as A. An incoming equality prefix can itself be zero. Never divide by it. The centered word projection needs its variance on both endpoints. A mixed fraction has a different constant in the first transition only.

Test a kernel that consumes the previous challenge, writes the folded rows and at the same time accumulates one endpoint and curvature for the new suffix. Preserve both child lanes and the order of numerator and denominator. The fraction projection is bilinear after adding a fixed multiple of the right denominator to its numerator. Can that change of variables be delayed or undone exactly before the terminal emission?

Compare complete packets on the H100, including both policies and short histories. Separate savings in array reads from extension multiplications and any cost of register pressure. Keep the [older checkpoint option](I0178-checkpoint.md) separate.

[The normalized carry](../Akita/FoldCarry.lean) and right-child change of basis preserve the old wire, including zero coordinates. [The joint test](../observations/O0295-fold-carry.md) saved about 81 ms on the large greedy case. Keep the fused pass and evaluate [the missing pair level](I0593-pair-curve.md) independently.
