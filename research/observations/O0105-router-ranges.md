---
id: O0105
from: [I0258, O0104, F1670, F1671, F1672, F1673, F1674, F1675, F1676, E02115, E02118, E02120, E02123]
keywords: [Maverick, router clamp, expert address, sigmoid, scaled input, padding, H100, Akita]
---

# Expert selection in the existing layer proofs

The [router experiment](../../bench/akita-opening-chain/research/router-ranges/README.md) covered 24 slots, 1,024 positions and the 24 odd layers of the fixed Maverick replay. The prover used eleven previously unused roles of the same 17-bit range product. It included the clamped high part, low bits, absolute clipping distance, earliest maximizing index and scaled expert input. The check uses a disclosed signed winning score for each choice. That score and the slot's trace commitment are bound before either lookup pole. The 215-polynomial trace schedule, both lookup points and the registered model are those of [O0104](O0104-last-decision.md).

## Checks

The [capture](../../bench/akita-opening-chain/results/router-ranges/all/h100/driver.log) compared all 589,824 choices, the winning scales and 3,019,898,880 selected input entries with the reference execution. All 24 predictions and the address digest matched. The [audit](../../bench/akita-opening-chain/results/router-ranges/all/verify.log) recovered 576 unchanged dense and 576 changed routed count digests, 2,304 matching products, 7,824 projected local claims, 48 common trace statements and the model opening. It separately checked two full histograms. The isolated receivers for slots 0 and 23 each rejected 7 score and framing changes, 5 decision changes, 14 table changes and 234 trace changes.

The [host check](../../bench/akita-opening-chain/results/router-ranges/control.log) covers the 524,288 wide logits, all four shifts, both clamp reversals, the smaller upper bound in the reference implementation, address ordering, selected input rounding, key placement and independent non-Boolean contractions. The [first launch](../../bench/akita-opening-chain/results/router-ranges/pilot/driver.log) stopped on a missing name in the live driver before the first routed layer. The second launch fixed its import.

## Measured costs

| Recipient bytes | Slots 0–15 | Slots 16–23 |
|---|---:|---:|
| Model and local messages | 979,458 | 928,258 |
| 48 trace messages with proofs | 4,305,690 | 4,250,394 |
| Table proofs | 440,832 | 440,832 |
| Checked side values and head score | 5,224 | 5,224 |
| Router scores | 49,152 | 49,152 |
| Total | 5,780,356 | 5,673,860 |
| Increase from O0104 | 52,904 | 52,904 |

Five additional 16-byte reads in all 48 traces cost 3,840 bytes per recipient. The 48 Akita proofs totaled 3,611,226 bytes. The model proof took 78,862 bytes. Their combined size fell by 88 bytes. The public registration, request and catalogs are separate.

| Seconds on one H100 | O0104 | Routing |
|---|---:|---:|
| Source read | 38.715 | 40.808 |
| Preparation including source read | 42.613 | 44.565 |
| Registration replay | 6.157 | 6.433 |
| Exposed work on traces | 59.087 | 66.447 |
| Replay through last trace | 185.679 | 192.674 |
| Model opening | 33.597 | 35.192 |
| Online interval through proof receipt | 219.398 | 228.081 |
| Device worker through local checks | 302.854 | 316.093 |

The [worker](../../bench/akita-opening-chain/results/router-ranges/all/h100/machine.json) had 13 host threads and a 251 GB cgroup limit. The [source](../../bench/akita-opening-chain/results/router-ranges/all/h100/volume.json) delivered 232.135 GB at 5.689 GB/s with conversion running concurrently. Peak GPU allocation was 72.270 GB, reservation 83.286 GB and host cgroup use 245.282 GB. The [trace intervals](../../bench/akita-opening-chain/results/router-ranges/all/h100/sealed.json) include 70.165 s overlapped with other work and 18.629 s waiting for responses. Each opening needed a single response. The 8.683 s difference in the two online intervals includes host and run variation.

## Scope

The check requires the intended bounded normalized input to the router and the prior projected product, range and opening assumptions. The same committed channel enters both router and expert-input equations. These experiments leave the source of that channel, the state chain, the untied embedding, the other internal nonlinear equations, privacy and a complete security argument open.
