---
id: O0108
from: [I0262, O0107, F1695, F1696, F1697, F1698, F1699, F1700, F1701, F1702, F1703, F1704, F1705, E02141, E02142, E02144, E02145, E02152, E02154]
keywords: [Maverick, clipped QKV, rotary embedding, variable width intervals, two typed lookups, H100, Akita]
---

# Clipped query, key and value words in the second tree

The [interval experiment](../../bench/akita-opening-chain/research/clamp-starts/README.md) extended the existing [gate proof](O0107-gate-intervals.md) with 14 active roles. On 24 requests of 1,024 tokens each, 36 layers used rotary arithmetic and 12 layers used ordinary arithmetic. The [host control](../../bench/akita-opening-chain/results/clamp-starts/control.log) matched the pinned gate and clamp tables on every admitted high word. The [device replay](../../bench/akita-opening-chain/results/clamp-starts/all/h100/driver.log) also compared independent raw and clipped captures against all seven encoded pieces.

## Measured cost

These two independent runs used the same stopped-and-restarted H100 80 GB HBM3 and 13 host threads with the same 300 GB Network Volume. Reading 232,134,674,688 bytes took [41.33 s](../../bench/akita-opening-chain/results/clamp-starts/all/h100/volume.json). Source preparation including this read took 44.91 s, registered matrix replay 7.25 s and the [whole worker](../../bench/akita-opening-chain/results/clamp-starts/all/h100/completed.json) 464.44 s including controls. Each [online measurement](../../bench/akita-opening-chain/results/clamp-starts/all/h100/trace.json) includes embedding registration, inference, both trees, the signed openings and the final registered model opening.

| Quantity | Gate | Gate with QKV |
|---|---:|---:|
| Active roles of 64 | 48 | 62 |
| Distinct public rows before padding | 130,644 | 128,569 |
| Polynomials per trace | 267 | 291 |
| Bytes per signed source | 8,959,033,344 | 9,764,339,712 |
| All histogram preparation, s | 19.61 | 20.18 |
| Second occurrence product, s | 46.81 | 47.15 |
| Second count proof, s | 4.74 | 4.74 |
| Local trace sumcheck, s | 18.90 | 19.04 |
| Exposed signed-opening wait, s | 28.31 | 29.76 |
| Inference and trace interval, s | 308.31 | 330.66 |
| Registered model opening, s | 31.33 | 40.88 |
| Online, s | 339.86 | 371.77 |
| GPU allocated, GB | 79.009 | 79.713 |
| GPU reserved, GB | 81.082 | 81.571 |
| Host cgroup peak, GB | 245.346 | 245.368 |
| Slot 0 bytes | 6,991,546 | 7,023,249 |
| Slot 23 bytes | 6,884,442 | 6,916,145 |

Both representations used exactly 1,019,136 bytes of second-tree proof per client. The difference of 31,703 bytes is in the other receipts and trace data. The [48 openings](../../bench/akita-opening-chain/results/clamp-starts/all/h100/sealed.json) took one response each. The difference in online time includes a 9.55 s increase in the separate model opening and changes to the host and GPU overlap. It cannot be assigned entirely to the new checks.

## Independent verification

The [CPU reader](../../bench/akita-opening-chain/results/clamp-starts/all/verify.log) matched 8,455,716,864 Q/K/V values and 19,327,352,832 hidden gate/up pairs under the challenged relations. It accepted 2,304 products for each tree, two direct histogram pairs for each, all 589,824 route choices, 24 embedding reads, 1,128 state links, 24 last rows, 7,824 projected values and the registered model proof. Parsing and comparing the 24 separate clients and histogram controls took 48.765 s before the common opening verification. Each isolated client rejected 530 trace, 19 gate, 28 state, 14 table, 7 route and 5 decision changes.

The clipped values still require a bounded norm operand to recover the correct integer from the projected equation. [I0263](../intents/I0263-norm-sums.md) studies the two internal norms, the bound for the input of O and both residual differences. The causal attention computation and the combined security analysis are open. The experiment discloses the final row and assumes a trusted embedding registration.
