---
id: O0098
from: [I0252, I0248, O0095, O0097, F1638, F1639, F1640, F1641, F1642, F1643, E02063, E02064, E02065, E02066]
keywords: [Maverick, shared opening, normalized lookup, layer reduction, routed projection, conditional proof, memory, H100]
---

# One live replay linked 1,152 independent low-product proofs to one Akita model opening

The [worker](../../bench/akita-opening-chain/research/reunite/README.md) ran the original 24 Maverick requests of length 1,024 and all 48 layers on one H100 80 GB with 287 GB of host memory. It produced all occurrence proofs anew in groups of 12 and 12. The 13,953,024-byte ordered stream matched the [previous 24-wide run](O0097-low-products.md) byte for byte. The low read at each terminal plus the claimed high-word correction fixed the initial unrounded linear claim. Seven local row rounds supplied the two time vectors. Each layer released its raw values after accumulating the input projections and retaining the output rows. The unshifted head entered once. The [14 common rounds](../../bench/akita-opening-chain/results/reunite/h100/common.json) supplied one physical row and role point across slots. Twenty column rounds then gave one shared Akita statement.

## Measurement

The [idle monitor](../../bench/akita-opening-chain/research/volume/README.md#automatic-idle-detection) allowed a restart about 690 s into the idle period. Python was reachable 9 s after start. The [volume](../../bench/akita-opening-chain/results/reunite/h100/volume.json) delivered 232,134,674,688 bytes at 6.395 GB/s. Host conversion overlapped that read. Source preparation took 40.027 s and checking the cached registration took 7.792 s. Hardware identity after restart and server caches were uncontrolled.

| Interval | Seconds |
|---|---:|
| Inference phases including capture, excluding the common reduction within the head timer | 65.581 |
| Keys, histograms and product proofs including both 12-slot groups | 30.346 |
| Public row coefficients | 2.126 |
| Independent high corrections | 3.778 |
| Local reduction including endpoint control | 2.667 |
| Retain output rows and projected inputs | 0.880 |
| Common materialization, 14 rounds and scaling | 3.365 |
| Model columns and Akita opening | 36.212 |
| First replay to proof receipt including interphase work | 145.957 |
| Worker including setup and post-proof controls | 221.324 |

The [layer records](../../bench/akita-opening-chain/results/reunite/h100/blocks.json) include 39.797 s total after capture. The [occurrence records](../../bench/akita-opening-chain/results/reunite/h100/products.json) are nested inside these intervals. The common reduction spent 1.782 s forming inputs, 0.014 s reducing them and 1.569 s applying the result. The [column stage](../../bench/akita-opening-chain/results/reunite/h100/opening.json) took 36.212 s versus 23.567 s in O0095. An extra 13 seconds cannot be assigned to the occurrence proofs by subtraction. [Host traffic](../../bench/akita-opening-chain/results/reunite/h100/traffic.json) still included 232,119,595,520 bytes during replay and two passes of 231,537,697,280 bytes for the model. Peak allocated and reserved GPU memory reached 79.278 and 82.619 GB. The highest sampled cgroup counter was 246.224 GB. These are individual observations.

## Verification boundary

The [CPU audit](../../bench/akita-opening-chain/results/reunite/h100-verify.log) matched all 24 predictions, the expert digest, the original registration and one identical statement and 78,800-byte Akita proof across 24 independent transcripts. It checked the worker's recorded comparisons of all 1,248 terminal input projections, 373 column samples and 52 response coordinates. Two isolated clients each verified the Akita proof with a separate executable. Their two packet layouts rejected 52 mutations altogether. Each isolated verifier checked a retained public histogram, rejected its alteration and ran six additional Akita rejection tests. The other count equations used trusted digests and recorded roots in this audit. All count products were checked in the original worker.

The packet alone costs 680,676 bytes in the first 16 slots and 679,524 in the last eight. With all 48 public count tables, add 25,165,824 bytes plus 768 bytes of high corrections, a 16-byte head and 832 bytes of input projections. Those last 1,616 bytes need separate authentication. The retained model proof does not establish these values, the remaining trace constraints, the final decision or overall Fiat–Shamir security. In particular 145.957 s is not comparable as a complete proof to the end-to-end [FlashProve interval](../../bench/akita-opening-chain/omega/README.md). The present input projections are only specified after the layer's trace is gone. The next question is whether they can be checked earlier.
