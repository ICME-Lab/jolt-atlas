---
id: O0275
from: [I0238, I0559, I0566, I0567, I0570, I0571, I0572, I0573, I0574, F2990, O0269, O0271, O0272, O0273, O0274, E04040, E04042, E04043, E04047, E04048, E04049]
keywords: [RunPod, CUDA, H100, Akita, fold preparation, stage two sumcheck, duplex, product slab, round readback, known row, Qwen3-0.6B]
---

# The long direct product lost 105 ms and the warm proof still varied by more

[Two launches](../../bench/akita-opening-chain/results/slab-repeat/first-machine.json) on the [same resumed worker](../../bench/akita-opening-chain/results/slab-repeat/machine.json) returned all 70 requested author and reader pairs. The first supplied the initial 19 controls. An incorrect local-count key stopped collection before the first cap case. The second supplied all 27 cap cases and the remaining 24 controls. Each case used a new process. The executable hashes and H100, Xeon 8462Y+, CPU quota and four-thread settings agreed. The [first](../../bench/akita-opening-chain/results/slab-repeat/first-volume.csv) and [second](../../bench/akita-opening-chain/results/slab-repeat/volume.csv) mounted reads of 311164928 bytes gave 235.78 and 1950.05 MB/s, respectively, with possible caching. The [earlier interrupted study](O0274-prover-bottlenecks.md) contributed no samples here.

## Supplied final direction

The [43 controls](../../bench/akita-opening-chain/results/slab-repeat/control.csv) include 36 rotated cases, four detailed duplex traces, two CUDA event runs and a further layout check. The [comparison](../../bench/akita-opening-chain/research/slab-device/README.md) matched every packet length and digest to its reference, verified in a separate directory without the private matrix and checked the whole decision tape through the final target. The [medians](../../bench/akita-opening-chain/results/slab-repeat/summary.csv) below use the three ordinary rotations only. CPU uses the measured host path. Split uses the original uninstrumented CUDA path with both source callbacks. All values are seconds. Warm time excludes model preparation. For 512 direct targets this separate model interval took 2.377 s on CPU and 4.184 s on split. The warm rankings assume its reuse.

| Targets | Layout | CPU warm | Split warm | Split product | Split dense sumcheck | Split opening |
|---:|:---|---:|---:|---:|---:|---:|
| 112 | direct | 4.691 | 1.692 | 0.0466 | 0.0244 | 1.346 |
| 112 | dyadic | 4.466 | 1.605 | 0.0087 | 0.0289 | 1.352 |
| 512 | direct | 8.052 | 2.470 | 0.1778 | 0.0545 | 1.302 |
| 512 | dyadic | 7.893 | 2.146 | 0.0151 | 0.0820 | 1.267 |

In the [measured split path](../../bench/akita-opening-chain/results/slab-repeat/times.csv), the 512 direct native median was 1.270 s. Fold preparation took 393 ms including opening rows and fold response sampling. Committing the next witness took 152 ms and the first and second sumchecks took 232 and 368 ms. The two source callbacks took 2.16 and 6.00 ms. These callbacks are inside the protocol. Do not add their times again. The [work counters](../../bench/akita-opening-chain/results/slab-repeat/work.csv) gave 12.54 ms for all searches and 3.61 ms for the 353 sumcheck searches. In the single detailed run, 381 unmasked 32-byte opening outputs together took about 37 microseconds and caused no permutation. The application had separate costs, including 3.68 ms for its 32-byte outputs. Timer overhead and variance limit these values. They point first to the volume of data processed by the native algebra. All challenges and search rules remain in force.

The [event trace](../../bench/akita-opening-chain/results/slab-repeat/kernels.csv) on the long direct case counted 2033 descents, trees and collections each, taking 18.58, 17.67 and 11.15 ms on device. Their event durations exclude host dependencies and cannot be used to price a synchronization-free implementation.

## Supplied last state and sum of updates

The [27 additional proofs](../../bench/akita-opening-chain/results/slab-repeat/slabs.csv) use the different [public terminal](O0271-tied-terminal.md). Each matches its own [host packet](O0273-product-slabs.md). Use three rotated pairs for each line. The ratios are medians of matched quotients, with cap 24 over cap 21 and both using stars. Application time subtracts that trial's opening from its warm interval. The [full table](../../bench/akita-opening-chain/results/slab-repeat/paired.csv) includes the independent reader, tracked allocation, calls, transfers and extrema.

| Targets | Layout | Reads | Product medians in ms | Application ratio | Warm ratio | Reader ratio |
|---:|:---|:---|:---|---:|---:|---:|
| 512 | direct | 2033 → 526 | 180.80 → 75.87 | 0.848 | 0.992 | 0.754 |
| 112 | direct | 467 → 125 | 46.34 → 23.63 | 0.888 | 0.964 | 0.868 |
| 512 | dyadic | 81 → 81 | 14.95 → 14.81 | 0.997 | 0.974 | 0.999 |

On the first line the packet shrank from 721803 to 492745 bytes and the tracked peak grew by 616792064 bytes. The product ranges were disjoint. Warm intervals were 2.126–2.341 and 2.142–2.195 s and their ordering is unresolved. The cap changes the transcript even in the dyadic control. Reusing 2057 known direct scores at cap 24 left 256 slots and 526 reads. Its median application ratio was 1.004 relative to full stars at 24. The two other local cases also kept the same padded sizes. Revisit reuse when it crosses a padding threshold.

These measurements cover two explicit disclosure choices. Neither includes proving the 56 updates or producing the full hidden trace. Verification of a tape with discrepancies records those discrepancies. It does not certify that the proposed answer was the model's choice.
