---
id: I0206
from: [I0001, I0107, I0179, I0186, I0187, I0191, I0193, I0194, I0195, I0201, I0202, I0205, F1146, F1149, F1161, F1191, F1218, F1229, F1238, F1243, F1342, O0060]
keywords: [round by round soundness, GKR, cut, ordered branches, affine batching, Fiat-Shamir, shared lookup, adaptive transcript, loss budget]
---

# Does every local tree have to pay for an error at the cut?

In the two [scalar](../../bench/akita-opening-chain/research/qwen-fold/cut.inc) and [fraction](../../bench/akita-opening-chain/research/qwen-fold/fraction_cut.inc) cuts, the local pairs enter the transcript together. A false upper endpoint passing the explicit equality must leave at least one false pair. The true candidate fixes which ones. Condition on that prefix. Could we follow just one false restart, leaving the other local descents entirely unpriced for this particular fault?

This is a variant of the false-claim state used in [round-by-round soundness](https://eprint.iacr.org/2018/1004.pdf#page=9) and the [GKR layer argument](https://people.cs.georgetown.edu/jthaler/GKRNote.pdf). In this application the other branches still influence the same final linear equation. They can depend on the earlier branch. A maximum over disjoint paths needs an argument about that interaction. The [Akita checkpoint theorem](https://opencryptology.org/2026/1983/text#page-78) distinguishes a weighted set of visited addresses from a worst-case per-query loss. Do not reduce the price of a fresh query merely because an observed honest transcript is cheap.

## Test for a surviving error

In the [range loop](../../bench/akita-opening-chain/research/qwen-fold/packed.inc), hold the original tables fixed. Interpret every term on the true sources including the still deferred contribution from the exponential lookup. Let A be the running difference. For a gap group let D be the error of its terminal scalar read, T the discrepancy of the submitted score total and e the two endpoint discrepancies of that score. Up to signs, the transition is

    A ↦ A + u e₀ + v e₁ + w (D − T).

The scalar multiplier is fresh after the endpoint mixer and the entire tuple is fixed before u and v. For an ordinary group T and e vanish. A wrong D either reaches w or forces a wrong T. Except for loss in that branch's quadratic score rounds, a wrong T forces a nonzero e. Thus the transition from an arbitrary A is a nonzero affine polynomial. After this transition, a nonzero A makes the next one nonzero as a polynomial even if all its new coefficients are arbitrary. The fraction groups use four terminal coefficients instead. Reusing a coefficient chosen before the tuple is fixed can invalidate the argument.

Count one bad field unit per remaining affine step on a uniform continuation, and the local descents and score rounds of the selected pair only. Prove a uniform bound for adaptive continuations. Test every pivot position at real height and compare to charging every branch. Keep any errors associated with establishing genuine terminal reads, visibility, the late candidate, the other reductions, actual hash addresses and Akita extraction separate. The two cuts need their own boundary conditions. Assume independent continuations after the split. Pooling early tail rounds or using a different order can change those conditions.

## Result

[F1387–F1401](../Akita/CutPath.lean) prove the affine continuation and the rule for choosing a wrong restart after fixing the cut. F1392 allows arbitrary future coefficient vectors depending on all earlier draws. Intervening independent draws can be fixed as a tape, leaving a deterministic adaptive strategy. The incoming constant must be the true running discrepancy. If a later branch can add an unweighted arbitrary term, F1391 shows why it fails. The score endpoints must be fixed before the weights. For the two cuts the [17 executed paths](../../bench/akita-opening-chain/results/cut-path/paths.csv) have the same per-path numbers across the reference, direct edges, reduced edges and folded vocabulary variants. These measurements are about message order and shape only.

For the ordinary 1,024-row scalar path take the initial two-unit root charge plus 598 upper units. With zero-based index i the continuation costs the chosen descent, twice the selected score length and 10−i fresh additions. The maximum is 296 at i = 2. The analogous fraction units are 3 + 567 + 191. This replaces 3,127 + 1,865 by 896 + 761. The [earlier total](I0195-tree-ledger.md) for trees including scores would move from 8,407 to 5,072. This saves probability budget for the ordinary interactive experiment. It removes no messages or arithmetic by itself.

Assume the candidate, the true readings of the residual equations including the deferred lookup contribution, and propagation through the other reductions. The partial one-completion ledger with 331 model units and 140 extra visibility units then fits 115 bits using two 18-bit comparison guards. One fewer bit on either guard while keeping the other fixed exceeds that budget. This calculation concerns a specified part of the proof only. It does not include adaptive prover queries. In particular, the uniform continuation proof cannot replace the sum over addresses in Akita's checkpoint argument without an additional result.
