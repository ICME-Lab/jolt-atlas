---
id: O0109
from: [I0263, O0108, F1706, F1707, F1708, F1709, F1710, F1711, F1712, F1713, F1714, F1715, F1716, F1717, E02151, E02153, E02155, E02157, E02161, E02163, E02164, E02165]
keywords: [Maverick, two row sums, RMSNorm, reciprocal rounding, typed products, residual differences, H100, Akita]
---

# Recovering every internal norm with two bounded sums

The [two-sum experiment](../../bench/akita-opening-chain/research/norm-sums/README.md) added the two internal normalizations to the [clamp proof](O0108-clamp-starts.md). The reference compares every quotient and reciprocal on 24 requests with 1,024 positions at each of 48 layers. The new type also checks the attention output range used in the O projection. The [host checks](../../bench/akita-opening-chain/results/norm-sums/control.log) include the two signed endpoints, the exact largest admitted energy, negative shifts of the labels, off-cube contractions and a control of the first fold.

A [first device attempt](../../bench/akita-opening-chain/results/norm-sums/pilot/driver.log) stopped after the first two sets of products. The 109-field reduction crossed a signed 32-bit address. The [successful replay](../../bench/akita-opening-chain/results/norm-sums/all/h100/driver.log) uses 64-bit base offsets and retires the raw accumulator after its last row projection. The H100 80 GB HBM3 had 13 host threads. It read 232,134,674,688 bytes from the same 300 GB [Volume](../../bench/akita-opening-chain/results/norm-sums/all/h100/volume.json) in 54.27 s. Complete preparation took 58.90 s, registration replay 6.14 s and the [worker](../../bench/akita-opening-chain/results/norm-sums/all/h100/completed.json) 513.26 s. Online includes the embedding, inference, signed sources and final model opening.

| Quantity | Two typed or scalar domains | Three domains |
|---|---:|---:|
| Polynomials per layer | 291 | 342 |
| Signed source, bytes | 9,764,339,712 | 11,475,615,744 |
| All histogram preparation, s | 20.18 | 9.51 |
| Second occurrence argument, s | 47.15 | 31.88 |
| Third occurrence argument, s | 0 | 28.00 |
| Third count argument, s | 0 | 4.81 |
| Equation preparation, s | 21.06 | 40.32 |
| Local reduction, s | 19.04 | 26.96 |
| Exposed signed-opening wait, s | 29.76 | 27.08 |
| Inference and trace, s | 330.66 | 367.22 |
| Registered matrix opening, s | 40.88 | 40.66 |
| Online, s | 371.77 | 408.05 |
| GPU allocated / reserved, GB | 79.713 / 81.571 | 83.655 / 84.178 |
| Host cgroup peak, GB | 245.368 | 245.513 |
| Slot 0 bytes | 7,023,249 | 9,681,625 |
| Slot 23 bytes | 6,916,145 | 9,574,521 |

All [48 signed openings](../../bench/akita-opening-chain/results/norm-sums/all/h100/sealed.json) needed one response. A single histogram per typed domain and grouping equal keys within a warp reduced the time spent preparing multiplicities and proving gate occurrences in this run. The change of exposure, CPU work, group sizes and matrix loading also enter the online result. Two individual runs cannot isolate all these effects.

## Acceptance and limits

The [CPU verifier](../../bench/akita-opening-chain/results/norm-sums/all/verify.log) reconstructed 2,359,296 norm rows, checked 2,304 added products and compared two direct histogram pairs per domain. It accepted all 24 outputs, 1,128 residual transitions, 24 last rows, 7,824 projected claims, 49 signed trace and embedding openings and the registered model proof. The initial CPU pass including recovery and histogram controls took 64.346 s. Both isolated clients rejected 882 trace changes, 19 changes to each additional tree, 28 boundary and request changes, 7 router, 14 original table and 5 decision changes.

The raw row records account for 1,572,864 bytes per client. The third proof records cost 1,019,136 bytes. All other increments total 66,376 bytes. This does not authenticate the attention function itself. [I0264](../intents/I0264-causal-maverick.md) uses earlier Q10 reductions to address that question. Projections have conditional soundness, the last outgoing state only needs its final position, the weight registrations are trusted and there is no privacy claim.
