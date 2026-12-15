---
id: O0111
from: [I0264, O0109, F1718, F1719, F1720, F1721, F1722, F1723, F1724, F1725, F1726, F1727, F1728, F1729, F1730, F1731, F1735, E02167, E02169, E02171, E02183, E02188, E02198, E02205, E02207, E02209]
keywords: [causal attention, Maverick, selected maximum, GQA, mirrored rectangle, Akita, independent verification, H100]
---

# A causal attention check on the signed layer trace

[The experiment](../../bench/akita-opening-chain/research/causal-maverick/README.md) combines the Q10 mirror, weighted rounding and maximum-address checks with the different Maverick head ratio, exponential and scaling. [Host controls](../../bench/akita-opening-chain/results/causal-maverick/control.log) include 2:1 and 5:1 sharing, ties, endpoint shifts and direct and transposed sums. [The integer results](../Akita/CausalMaverick.lean) have [separate axiom checks](../../bench/akita-opening-chain/results/causal-maverick/axioms.log).

[The first trial](../../bench/akita-opening-chain/results/causal-maverick/pilot/driver.log) ran out of device memory on a routed layer. Retaining compressed expert bytes allowed two complete layer checks. [That trial](../../bench/akita-opening-chain/results/causal-maverick/layers01/driver.log) failed to encode 294 fields with a one-byte length. [After widening](../../bench/akita-opening-chain/results/causal-maverick/partial/driver.log) a 12 GiB contiguous allocation failed. The successful worker used expandable segments and six-slot value batches. It regenerated the values after the score reduction.

## Scope and costs

The [successful run](../../bench/akita-opening-chain/results/causal-maverick/all/h100/driver.log) used an H100 80 GB HBM3 with 13 CPU threads, 24 slots of 1024 tokens and 48 layers. [The retained 300 GB Volume](../../bench/akita-opening-chain/results/causal-maverick/all/h100/volume.json) served 232,134,674,688 bytes in 41.975 s at 5.530 GB/s. The [source audit](../../bench/akita-opening-chain/results/causal-maverick/all/h100/source-audit.json) took 45.171 s including the read and overlap. Reusing the model registration took 6.750 s. The entire [worker](../../bench/akita-opening-chain/results/causal-maverick/all/h100/completed.json) took 743.448 s. The online interval includes embedding enrollment, model execution, traces, profiles and the common opening. The following are observations on separate runs with different schedules. Some intervals overlap.

| Quantity | [Before attention](O0109-norm-sums.md) | Including attention |
|---|---:|---:|
| Polynomials per layer | 342 | 423 |
| Source bytes per layer | 11,475,615,744 | 14,193,524,736 |
| Image transformation, s | 4.282 | 6.311 |
| Low-word interval, s | 40.922 | 54.545 |
| Gate occurrences, s | 31.883 | 33.241 |
| Norm occurrences, s | 28.000 | 27.781 |
| Attention proof, s | 0 | 94.320 |
| Equation preparation, s | 40.322 | 67.751 |
| Local reduction, s | 26.961 | 47.466 |
| Exposed opening wait, s | 27.079 | 88.703 |
| Inference with trace, s | 367.22 | 611.726 |
| Model opening, s | 40.66 | 36.867 |
| Online, s | 408.048 | 649.008 |
| Peak device allocated / reserved, GB | 83.655 / 84.178 | 81.194 / 84.090 |
| Peak host cgroup, GB | 245.513 | 245.657 |
| Recipient 0 bytes | 9,681,625 | 11,080,759 |
| Recipient 23 bytes | 9,574,521 | 10,973,655 |

[The fourth argument](../../bench/akita-opening-chain/results/causal-maverick/all/h100/attention.json) took 27.815 s for occurrences, 4.734 s for counts, 16.536 s for scans and setup, 0.810 s for scores, 7.869 s for values, 28.412 s for keys and 7.276 s for address rounds. There is other overhead inside the 94.320 s. The 48 records add 1,294,848 bytes per recipient. All [48 layer openings](../../bench/akita-opening-chain/results/causal-maverick/all/h100/sealed.json) used one response each and totalled 3,611,508 bytes. [The 78,948-byte model proof](../../bench/akita-opening-chain/results/causal-maverick/all/h100/opening.json) used one scan. Run times cannot isolate the cost of the new equations alone.

## What the reader checked

[The CPU audit](../../bench/akita-opening-chain/results/causal-maverick/all/verify.log) matched the registered model, all 24 predictions and the expert digest. The proof covers 47,185,920 attention rows. The reader checked 2,304 added products and two direct histogram pairs, 2,359,296 normalization rows, 1,128 state links, final decision checks and 7,824 projected claims. It parsed each slot independently and checked the 49 shared embedding and layer openings once. Processing the per-slot material and controls before that common check took 113.215 s on the local machine during concurrent replay.

The first isolated test exposed a variable shadowing error in the mutation driver. A subsequent change to an already consumed score challenge survived in the later trace equations. The [revised test](../../bench/akita-opening-chain/research/causal-maverick/reader.py) checks that separation directly and mutates a transmitted sample in every score round. Each isolated client 0 and 23 checked the model and 49 openings without other clients' packets. Each rejected 56 attention, 19 gate, 19 norm, 28 boundary, 7 router, 14 low table, 5 decision and 1,266 trace changes.

Acceptance is conditional on the pinned integer procedure, registered weights, authentic statements, polynomial checks and Akita assumptions. The final residual, router scores and norm information are disclosed. These tests supply no global Fiat–Shamir or privacy guarantee, no matched FlashProve speed result and no extrapolation to other models.
