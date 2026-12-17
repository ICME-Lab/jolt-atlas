---
id: I0595
from: [I0224, I0590, F1546, F1547, F3943, F3944, O0293, O0296, E04217]
keywords: [CUDA, trace plane, in-place fold, bit permutation, workspace, product sumcheck, jump correction]
---

# Can a single coefficient allocation carry the entire trace reduction?

The old [doubling bands](../Akita/SparseLevels.lean) avoid overwriting unread pairs at the cost of dependent steps. Here the [logical integers](../Akita/TraceBias.lean) are available separately. One pair of field coefficients can turn into two folded fields without shrinking. The second round halves that footprint. Can a layout chosen before either challenge make both operations in place with complete parallelism?

For 4n coefficients split logical bits into quartet i, pair b and side k. Use physical slot 2i+k+2nb. Include each sparse jump in this permutation. Keep the two challenge groups separate, even if the second message is computed while writing the first fold. The second fold writes only the first half. Use the released half for the remaining ordinary folds. Keep all padding biases, column order and physical openings. Account for other peaks, arena capacity, memory coalescing and latency separately.

[F3979–F3985](../Akita/TraceLayout.lean) establish the array permutation, disjoint access and two-fold message. [O0299](../observations/O0299-trace-layout.md) also applies it to moment products with different padding. The address result takes the decoded operands as given. The implementation must preserve those operands until the two folds finish.
