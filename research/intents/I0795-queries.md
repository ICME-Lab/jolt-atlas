---
id: I0795
from: [I0778, I0785, I0787, I0793, I0794, I0643, I0730, F1484, F5914, F5956, F5961, F5992, F6160, F6183, F6201, F6215, F6219, O0418, O0419, E05614]
keywords: [high coordinates, joint verification, signed projection, histogram limbs, matrix projection, linear trace, source linkage]
---

# What exactly must the three joint queries open?

Work from the three scalar evaluations in [wire.rs](../../qwen3-4b-proof/src/wire.rs). The low parts have 18, 30 and 30 coordinates. The ten high entries split into eight, zero and two. Both the arrays and their transmitted low evaluations must be fixed before this split. The two session entries follow it. Prove that the histogram and physical weight vectors agree with all their low projections under this schedule.

Reconstruct 32 histogram blocks of eight signed words per extension entry as used by [column.rs](../../qwen3-4b-proof/src/column.rs). Recover the four logical evaluations using the actual edits and the original 30-coordinate order. The final scalar trace check needs an independent reconstruction of the coefficient vector and the true early source.

Combine with the 17-round, matrix and earlier reductions. Identify any assumed layout equations, all unproved transcript conditions and the difference between true scalar evaluations for consistent candidates and acceptance of the native byte stream.
