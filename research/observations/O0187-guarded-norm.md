---
id: O0187
from: [I0146, I0147, I0161, I0432, I0468, I0469, I0470, F3211, F3212, F3215, F3216, F3217, F3218, F3219, F3220, F3221, O0005, O0186, E03338, E03340, E03343, E03345]
keywords: [Qwen3-0.6B, RMSNorm, Q10, sparse edges, guarded normalization, weak division, residual split, integer replay, stride prime]
---

# Two exact encodings recovered every old Q10 normalization result

Replayed the nine requests and 57 state stages from [O0005](O0005-high.md) using the original X, row energy, gain g, floor root and integer reciprocal. The [step records](../../bench/akita-opening-chain/results/guarded-norm/steps.csv) agree with all 513 archived X and Y maxima, counts of high corrections, gain maxima and tie counts. The separate p1001 run has the same normalization statistics as pmax and is excluded from the pooled row. Every comparison uses fixed old states.

The [summary](../../bench/akita-opening-chain/results/guarded-norm/summary.csv) covers 434,141,184 original scalar outputs.

| Encoding | Ordinary range occurrences including X | Label occurrences | Extra edge addresses | Y high corrections |
|---|---:|---:|---:|---:|
| Original | 1,736,564,736 | 0 | 0 | 1,141,594 |
| Enlarged dyadic | 868,282,368 | 434,141,184 | 0 | 0 |
| Guarded prime | 1,302,423,552 | 0 | 70,716 | 1,141,594 |
| Stride prime with changed reciprocal | 1,302,423,552 | 0 | 0 | 1,141,582 |

The [dyadic encoding](../intents/I0469-dyadic-lift.md) used H=256 with peak honest high quotient 2,249. It decoded all old Y and remainder values. Its label is the top byte of an unsigned word. The [guarded encoding](../intents/I0470-guarded-norm.md) with m=239 also returned all old Y and remainder values. It needed 162.887 edge sites per million, including 11,237 exact ties. Seven upper bytes lay outside the two extreme byte values. A three-byte index within a stage and one byte per exception give 282,864 bytes over the nine requests before counts. For p1001 the same computation needs 9,596 entries or 38,384 bytes plus counts. The directory is public in this proposal.

Using J=4,294,639,621 and round(64J/h) with the old floor root h changed 50,386,407 outputs. Against 64Xg/√(4S+4295) computed in binary64 the pooled RMS error fell from 1.078663 to 0.288843 integer units and the peak absolute error from 2,949.049 to 12.373. These comparisons retain the old quantized input and gain, so they cannot measure accuracy relative to unquantized inference or task quality after feeding the new states forward.

All four variants still use three dense signed source words. An occurrence count omits tree structure, histogram and opening costs, selector evaluation and proof messages. Neither an authenticated composition nor a timing result is claimed. See the [procedure](../../bench/akita-opening-chain/research/guarded-norm/README.md).
