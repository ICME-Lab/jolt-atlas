---
id: O0099
from: [I0253, O0098, F1644, F1645, F1646, F1647, F1648, E02070, E02071, E02072, E02073]
keywords: [Maverick, early projection, relative column, expert bits, input reconstruction, local authentication, Akita, H100]
---

# The final model reads can be reconstructed from queries made within each layer

The [worker](../../bench/akita-opening-chain/research/early-inputs/README.md) repeated the 24 Maverick requests of 1,024 positions, using the same 48 layers and head as [O0098](O0098-reunite.md). Each layer now processes its occurrence proofs in three groups of eight, retains the matrix while reducing its local columns, then releases both it and the input after the reverse projection. For every slot the retained data include 277 early input evaluations. The shared statement still has 373 weight values and one Akita proof.

[All 1,248 input reads](../../bench/akita-opening-chain/results/early-inputs/h100-verify.log) reconstructed in the individual CPU packet checks agreed with the direct contractions. All predictions, the expert digest, the registration and all 1,152 occurrence transcripts matched their earlier values. Each isolated check on slots 0 and 23 used a real public histogram for one layer, checked the rest against archived boundaries and ran an independent Akita verifier. The checks rejected 64 altered packets or side inputs, two changed histograms and twelve Akita controls. All histograms were tested on the device worker.

## Measurements

The same stopped Pod was restarted a second time. Python was reachable 8 s after restart. The [volume](../../bench/akita-opening-chain/results/early-inputs/h100/volume.json) delivered 232,134,674,688 bytes in 36.292 s (6.396 GB/s). The [source check](../../bench/akita-opening-chain/results/early-inputs/h100/source-audit.json) including overlapped conversion took 39.858 s. The cached registration took 6.713 s. The H100 worker had 287 GB of host memory. Caching and physical GPU identity were uncontrolled.

| Quantity | O0098 | Early inputs |
|---|---:|---:|
| Online replay through proof receipt, s | 145.957 | 154.934 |
| Whole worker, s | 221.324 | 235.518 |
| Peak allocated, GB | 79.278 | 69.472 |
| Peak reserved, GB | 82.619 | 77.790 |
| Highest sampled cgroup counter, GB | 246.224 | 245.098 |
| Akita proof, bytes | 78,800 | 78,716 |
| Client packet for slots 0–15, bytes | 680,676 | 979,312 |
| Client packet for slots 16–23, bytes | 679,524 | 928,112 |
| Trusted side data with public counts, bytes | 1,616 | 5,216 |

The [49 reductions](../../bench/akita-opening-chain/results/early-inputs/h100/early.json) took 13.086 s, including 3.688 s for initial rows, 2.572 s for the first projection, 0.362 s for input assembly, 0.480 s for columns, 5.885 s for the other projection and 0.100 s for replacement. The [48 blocks](../../bench/akita-opening-chain/results/early-inputs/h100/blocks.json) took 52.519 s including all except the head's 0.110 s share of those reductions. Inference and capture excluding the two nested head reductions took 62.239 s. The [common reduction](../../bench/akita-opening-chain/results/early-inputs/h100/common.json) took 2.922 s and [columns and opening](../../bench/akita-opening-chain/results/early-inputs/h100/opening.json) 36.551 s. These individual runs change both group size and the schedule. The difference in total time cannot be assigned entirely to local projections.

## Remaining evidence

The local points precede trace release. Their correctness is still a premise. In addition to 25,165,824 public histogram bytes per client, there are 48 high corrections, one head claim and 277 early input values to authenticate. The final 52 projections require no additional trust. The intermediate tables, route, nonlinear constraints and final output still require checks. This measures part of the proof and gives no complete Fiat–Shamir or privacy guarantee.
