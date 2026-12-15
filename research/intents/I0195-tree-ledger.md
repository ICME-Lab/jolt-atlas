---
id: I0195
from: [I0001, I0130, I0154, I0156, I0175, I0179, I0186, I0187, I0192, I0193, I0194, F0534, F0931, F0976, F0989, F1035, F1038, F1146, F1149, F1150, F1160, F1161, F1162, F1191, F1218, F1227, F1229, F1231, F1232]
keywords: [round by round soundness, challenge accounting, LogUp-GKR, product tree, continuation, transcript, Akita]
---

# How much of the conditional comparison budget do the actual tree reductions consume?

Use [FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L86-L100) for the equality rounds and distinguish [its noninteractive theorem](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/THEOREM.md) from a statement about ideal independent field draws. Use [I0194](I0194-endpoint-risk.md) to charge the actual weighted levels. Can we bound the sum from a public schedule, independently of the realized challenges?

## From parent to children

On each previously fixed transcript, a wrong parent that passes a checked level either loses the discrepancy during the weighted rounds or leaves a false pair. If the pair were correct, the verifier's last multiplication or projected fraction equation would give a correct scalar. The next table is the same table in that equation. At depth zero this is a direct equality for the scalar, with one extra projection for a fraction. For a nonempty level keep both parent values. Check both sides of every restart before the next challenge. When a last pair really is collapsed to one value, pay one more field unit for that last interpolation.

An ordered root list at depth k needs at most k units by [F0976](../Akita/MultipleRoots.lean) or [F1161](../Akita/CutFractions.lean). The comparison of count powers is meaningful only after the bit and mass checks. Bound each false root section and each following reduction conditionally. Include all branches conservatively. A local restart has no new root list. Distinguish the event that all true comparisons pass a wrong statement from the event that a submitted false product reaches a correct leaf read.

## Public schedule

Read the ordered verifier events with the Akita diagnostic hook of [I0130](I0130-suffix.md) in a separate process. Reconcile the lengths of the three application messages and the sequence of sites, taking account of the absent first slope. Count tree costs, comparison costs and the arithmetic left for other checks separately. Retain the model reduction, leaf links, kernels, independent endpoint openings, integer bounds, hash queries, repetitions and PCS soundness as distinct obligations. Measuring a successful execution does not prove that every transcript follows the expected control flow.

## Conditional result

[F1233–F1244](../Akita/TreeLedger.lean) cover the child equations and the budget of each interval. See [the axiom check](../../bench/akita-opening-chain/results/tree-ledger/axioms.log). For the levels of depths k through n−1, set f=0 for a scalar and f=1 for a pair of numerator and denominator. The local cost is (n−k)(n+k+f−1) before any root-list charge or last interpolation. Each level sends max(2d−1,0)+2(1+f) elements, enough to cover a last fold whenever the interval is nonempty. The separate root-list challenge costs at most k. An upper cut checks both endpoints by equality, so no final interpolation is needed there. A local restart receives both endpoint values directly.

For the proposed 1,024-row layout, the scalar counts over the intervals in F1243 sum to 6,018. The fractions add 2,111. There are four high-point projections of lengths 2, 7, 5 and 3, plus 16 scalar and one table interpolation. In the seven input fraction trees [the grouped caller](../../bench/akita-opening-chain/research/qwen-fold/qa.rs) uses both raw children directly. Charge one unit for each vector of four terminal coefficients under [F1191](../Akita/GateProjection.lean), conditional on consistent downstream affine equations. The final interpolated value of those input trees is unused. This gives 8,170. The five separate score reductions have lengths 22, 22, 24, 24 and 24, for 237 units under [F1218](../Akita/BlockScores.lean). The [gate reduction](I0191-gate-projection.md) would add 331 including the explicit initial allowance on 38 panels. Using [I0179](I0179-comparison-risk.md) gives 254,803,968 + 8,170 + 237 + 331 = 254,812,706. The comparison term dominates. At q = (2⁶⁴−59)² the residual room at 100 bits is 13,622,749 units. This arithmetic omits the cost of proving the hypotheses.

For the [first two controls](../../bench/akita-opening-chain/results/tree-ledger/controls/sums.csv) with the older tree shapes, both readers have 16,555 tree units at 1,024 rows. The [application events](../../bench/akita-opening-chain/results/tree-ledger/controls/application.csv) count every file before the PCS, including calls outside the trees. The score column counts only the new grouped reduction. A zero in that column means the older scores were left uncharged. See the [per-path checks](../../bench/akita-opening-chain/results/tree-ledger/controls/levels.csv) and [compressed context events](../../bench/akita-opening-chain/results/tree-ledger/controls/contexts.csv.xz).
