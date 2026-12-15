---
id: O0062
from: [I0207, F1403, F1416, F1417, F1418, O0057]
keywords: [typed transcript plan, Akita, sparse fold, grinding, local error, Q10, Fiat-Shamir, per-query cost]
---

# The Akita opening has a measurable share of the error budget

The [pinned production schedule](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/transcript-grinding.md#fold-work-decision-and-total-security-accounting) on [seven verified openings](../../bench/akita-opening-chain/results/guard-budget/pcs.csv) charges between 268.967 and 282.523 units of 2⁻¹²⁸ if each field or sparse challenge predicate contributes once at its plan price. These conditional charges differ across the layouts. In each, the largest single charge is at most 2⁻¹²⁸ but the sum exceeds 2⁻¹²⁰. [F1416](../Akita/GuardBudget.lean) checks the threshold at the long prefix.

For the 1,001 predictions in p1001 the [six commitment groups](../../bench/akita-opening-chain/results/guard-budget/groups.csv) have 1,810 claims. There are 431 guarded field draws and eight guarded folds. The 13 sparse challenges share eight work messages. Fold responses contribute eight more nonces. All 447 nonces together occupy 455 of the 76,037 proof bytes. A single execution of each work predicate costs an estimated 18,944 candidates on average before retries. The reader matched every byte to the [typed steps](../../bench/akita-opening-chain/results/guard-budget/plan.csv.xz) and the [actual encoding](../../bench/akita-opening-chain/results/guard-budget/binding.csv.xz).

The extra application checks are substantial for an aggregate analysis. The [ordered list](../../bench/akita-opening-chain/results/guard-budget/application.csv) records 4,530 challenge calls on a reduced full vocabulary proof, including 260 calls without a derived loss. For these, the [cost scenarios](../../bench/akita-opening-chain/results/guard-budget/rates.csv) use the larger of arity and a stress parameter. They illustrate price sensitivity. The number of outputs is insufficient evidence for any particular degree.

These totals leave open the charged events of [Akita's extraction theorem](https://opencryptology.org/2026/1983/text#page-78), including the cost of obtaining a consistent candidate. Fold branching, retries, SIS, codec and the relation between a sponge and fresh ideal queries must be handled in context. The calculation does not establish an aggregate security level.
