---
id: O0079
from: [I0210, I0215, O0065, O0071, O0072, E01921]
keywords: [Q10, full request, count swaps, split histograms, expected trials, priced rounds, replay]
---

# Splitting the comparison reduced expected nonce work with little change in elapsed time

The [independent reader](../../bench/akita-opening-chain/results/split-checks/verified.csv) accepted all 29 archived cases for the same 1,001 greedy predictions over the full vocabulary. This covered 522 group checks. It rejected [70 alterations](../../bench/akita-opening-chain/results/split-checks/checks.csv) at seven configurations. The producer detected [two count exchanges](../../bench/akita-opening-chain/results/split-checks/examples.csv) between different keys, one across windows and one across slopes, even with equal panel totals.

The following [matched runs](../../bench/akita-opening-chain/results/split-checks/matched.csv) set a local target of 120. Each configuration occurred in all three order positions. The 13 public files of each repeat matched the respective reference. Times and process peaks are local M3 Pro medians. The [application trial counts](../../bench/akita-opening-chain/results/split-checks/work.csv) exclude the PCS.

| Windows | Slope groups | Bytes | Expected trials | Actual trials | Process s | Peak GB |
|---|---|---|---|---|---|---|
| 1 | 1 | 299,854 | 2,097,152 | 4,246,999 | 68.65 | 7.06 |
| 1 | 4 | 299,677 | 1,310,720 | 1,272,590 | 69.18 | 7.33 |
| 4 | 4 | 309,979 | 524,288 | 424,819 | 68.22 | 7.43 |

With four windows and four groups the [conditional accounting](../../bench/akita-opening-chain/results/split-checks/rates.csv) gives 114.64721 bits for one fixed replay, or 99.99994 after charging 2²⁰ additional queries at the peak price. These figures include PCS charges under the stated assumptions. They give no overall security guarantee. Increasing the local target from 126 to 127 raised the number of guarded application calls from 66 to 4,389.

[The later two-point control](O0071-two-point-request.md) removed application nonce work. [Direct bins](O0072-direct-bins.md) retained that property with 305,381 bytes. Retain this sweep as a control for the work and packet tradeoff. Changes this small on Q10 do not resolve the [large-model question](../intents/I0225-priorities.md).

[Replay instructions](../../bench/akita-opening-chain/research/split-checks/README.md) use the [public archive](../../bench/akita-opening-chain/results/split-checks/public.tar.xz) and [index](../../bench/akita-opening-chain/results/split-checks/public.csv). The catalog geometry used before proving is in [catalog-groups.csv](../../bench/akita-opening-chain/results/split-checks/catalog-groups.csv). The [actual groups](../../bench/akita-opening-chain/results/split-checks/groups.csv) cover all 29 openings.
