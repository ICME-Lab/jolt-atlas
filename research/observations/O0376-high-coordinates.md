---
id: O0376
from: [I0584, I0640, I0722, O0375, F5470, F5471, F5472, F5473, F5474, F5475, E05189, E05191, E05192]
keywords: [Qwen3-0.6B, GPU, H100, high coordinates, grouped projection, trace terminal, proof bytes, independent verifier]
---

# Two physical high axes save 26480 application bytes per vector

[Run 88](../../bench/akita-opening-chain/results/qwen3-joined/run88/summary.csv) uses the projected histogram and signed exterior of [run 87](O0375-joined-column.md), with the same model, policy, 1024 source positions, 1001 matching greedy decisions, measurements and exclusion rules. The w digests agree across leases. Each row uses the same H100 80 GB HBM3 within run 88. Reader times come from independent verification on the local host with three workers.

| Vector | High axes | App bytes | Total bytes | H100 ms | Predictions/s | Reader ms |
|---|---|---:|---:|---:|---:|---:|
| w | Neither | 95936 | 464478 | 594.94 | 1682.5 | 171.16 |
| x | Model | 84480 | 453321 | 595.06 | 1682.2 | 171.15 |
| y | Trace | 80912 | 449762 | 595.40 | 1681.2 | 170.96 |
| z | Both | 69456 | 438344 | 594.66 | 1683.3 | 172.47 |

The 144253-byte prefix stays fixed. Opening bytes change from 224289 to 224635 for w to z. In that comparison device matrix medians change from 12.58 to 12.44 ms and trace medians from 42.03 to 41.76 ms. The scans and group dimensions still have the same extent. The full time ranges overlap. Reservation changes from 49215963136 to 49218060288 bytes. Compared across runs to s, z saves 88585 bytes or 16.81% of the packet. At z the original schedule takes 595.13 ms for 438211 bytes. The pair takes 1058.06 ms for 732222 bytes and the reader takes 345.08 ms. Select each policy in advance.

[Tests](../../bench/akita-opening-chain/results/qwen3-joined/run88/actions.csv) accept all 44 named cases. All 128 expected reader rejections occurred. Two of the fourteen [author perturbations](../../bench/akita-opening-chain/results/qwen3-joined/run88/faults.csv) stopped during opening and the other twelve produced independently rejected packets. Positive repetitions and the unmodified fault path are byte stable. The new physical tests perturb a selector, the physical model reading, the delayed Value multiplier, the trace factor, its point and its physical reading.

Under the [fixed-claim conditions](../Akita/HighCoordinates.lean), apply [the quadratic exceptional-set result](../Akita/DeferredUpdates.lean) per round. Conditional on correct inputs, challenges and native binding, replacing the two list terminals costs at most (2·10+2·9)/|E| across their additional rounds per lane. The fresh linear combination already present has its own bound. The two list projection tests over ten and nine coordinates disappear for these groups. Keep native opening obligations for both new terminal points. There is no inference of total security bits from this comparison. In particular the altered schedule has no new native or Fiat–Shamir composition proof here.

Use [the reproduction notes](../../bench/akita-opening-chain/research/qwen3-joined/README.md) and [the kit description](../../bench/akita-opening-chain/research/qwen3-joined/axes.md). Use the small model as a projection and transcript control. For four larger groups the [same arithmetic](../Akita/HighCoordinates.lean) only predicts an endpoint count.
