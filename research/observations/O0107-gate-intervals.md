---
id: O0107
from: [I0261, O0106, F1685, F1686, F1687, F1688, F1689, F1690, F1691, F1692, F1693, F1694, E02132, E02133, E02134, E02135, E02138, E02139, E02140, E02143, E02146, E02149]
keywords: [Maverick, affine gate intervals, saturation, SiLU, signed up value, binary multiplicity, H100, Akita]
---

# All hidden gates with three typed lookups per entry

The [gate implementation](../../bench/akita-opening-chain/research/gate-intervals/README.md) added two product comparisons over a second public table to the [state-link workload](O0106-state-link.md). Each of the 24 clients has 48 layers of 1,024 positions with 16,384 hidden units at each position. Each unit uses one triple and two scalar lookups. In a routed layer the last half contains the selected expert. The same committed activation and up entries occur in the down input product.

The [enumeration](../../bench/akita-opening-chain/results/gate-intervals/table.log) validated both plateaus against the pinned SiLU table. It covered 8,388,608 gate inputs and 13,866,496 tail combinations. A central key allows arbitrary admitted t. The 65,236 gate triples share a public domain of 131,072 rows with 65,408 scalar values. [Host code](../../bench/akita-opening-chain/results/gate-intervals/control.log) checked the compiled encoder, signed compression and off-cube relation independently.

## Checked workload

The [initial device run](../../bench/akita-opening-chain/results/gate-intervals/pilot/driver.log) failed to allocate a 10 GiB matrix during a routed layer load. It had already processed three gate layers. The [resumed run](../../bench/akita-opening-chain/results/gate-intervals/all/h100/driver.log) released reduction scratch earlier, allocated weights before new inference scratch and reused the final head masks across the bit planes.

The complete [CPU audit](../../bench/akita-opening-chain/results/gate-intervals/all/verify.log) matched 19,327,352,832 hidden gate and up pairs under the product checks, 2,304 additional product roots, 2 direct histogram pairs, the original 2,304 products, 589,824 routed choices, all 24 tokens, 1,128 adjacent links, the final rows, 7,824 projected values, 49 trace and embedding openings and the registered model proof. The [initial CPU check](../../bench/akita-opening-chain/results/gate-intervals/all/initial-check.log) stopped at the bottom level. Its copy correction reused the roots of the product instead of the two poles. Correcting only that reader accepted the original worker archive. The first 24 CPU parses and cross-slot comparisons took 47.43 s locally before the common signed-source check. This interval includes archive processing and the two histogram controls.

Each isolated recipient rejected 19 gate changes including one that preserved both product roots, 414 trace changes, 28 token and boundary changes, 14 original table changes, 7 route changes and 5 decision changes. Each needed its own tokens, fixed setup including the [trusted embedding receipt](../../bench/akita-opening-chain/results/gate-intervals/embedding-pin.txt) and the expected answer. No other request or trusted projection scalar was used.

## Device, time and data

One H100 80 GB HBM3 with 13 host threads read the 232.135 GB source at [5.705 GB/s](../../bench/akita-opening-chain/results/gate-intervals/all/h100/volume.json) from the same 300 GB Network Volume. Source preparation took 44.06 s including that read. The registered matrix replay took 6.72 s. The [worker](../../bench/akita-opening-chain/results/gate-intervals/all/h100/completed.json) used 428.63 s including controls. The [online stage](../../bench/akita-opening-chain/results/gate-intervals/all/h100/trace.json) includes embedding registration, inference, 48 delayed trace commitments and proofs and the final model opening.

| Quantity | State link | Added gate relation |
|---|---:|---:|
| Polynomials per trace | 237 | 267 |
| Bytes per signed source | 7,952,400,384 | 8,959,033,344 |
| All histogram preparation, s | 1.89 | 19.61 |
| Additional occurrence products, s | 0 | 46.81 |
| Additional binary count proofs, s | 0 | 4.74 |
| Local trace sumcheck, s | 9.35 | 18.90 |
| Exposed signed-opening wait, s | 19.71 | 28.31 |
| Inference and trace interval, s | 214.06 | 308.31 |
| Registered model opening, s | 45.70 | 31.33 |
| Online, s | 259.89 | 339.86 |
| GPU allocated, GB | 76.983 | 79.009 |
| GPU reserved, GB | 82.903 | 81.082 |
| Host cgroup peak, GB | 245.294 | 245.346 |
| Slot 0 bytes | 5,933,784 | 6,991,546 |
| Slot 23 bytes | 5,826,680 | 6,884,442 |

The [new tree](../../bench/akita-opening-chain/results/gate-intervals/all/h100/gate.json) uses 1,019,136 bytes per client. The remaining 38,626 additional bytes include changes in the trace, embedding and model proofs. All 48 [trace openings](../../bench/akita-opening-chain/results/gate-intervals/all/h100/sealed.json) finished on the first response. These are two single runs on different physical hosts. The 79.97 s difference includes variation in the model opening, CPU and overlap. Stage totals measure more specific work and some overlap. Histogram workers currently repeat the same count computation during generation.

## Limits

Coverage of the public table and an integer lift for bounded operands do not supply the missing operand bounds. The local products are challenged projections. The internal norms and attention function and their interaction with the two residual increments remain to be checked. A global soundness budget still needs the compression, reductions, openings and registration assumptions. The last row remains disclosed. [I0262](../intents/I0262-clamp-starts.md) investigates reusing the unused role space and shortening the central gate interval.
