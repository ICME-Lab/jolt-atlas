---
id: O0080
from: [I0224, F1550, O0072, O0075, E01924, E01927, E01934]
keywords: [LogUp-GKR, Q10, memory footprint, product tree, checkpoint restoration, in-place folding, Metal]
---

# Omitting two levels moved the process peak to restoration

[Three rotated trials per policy](../../bench/akita-opening-chain/results/sparse-levels/rotations.csv) used the full-vocabulary p1001 Q10 request on an Apple M3 Pro, one Metal producer, four Rayon threads and large paired restoration. An unchanged separate reader accepted each packet. All 117 [file comparisons](../../bench/akita-opening-chain/results/sparse-levels/matches.csv) matched the 13 public files of the 305,381-byte direct comparison. The first dense control preceded a pause. An interrupted run and a mislabeled dense repeat were excluded. The later trials overlapped low-priority model planning. These times cannot isolate an effect on speed.

| Producer | Upper scalar tree bytes | Upper fraction tree bytes | One local tree bytes | Median process peak bytes |
|---|---:|---:|---:|---:|
| Dense | 2,147,483,616 | 2,147,482,624 | 1,879,048,192 | 8,985,563,904 |
| Overwrite | 2,147,483,616 | 2,147,482,624 | 1,879,048,192 | 9,085,899,520 |
| Overwrite and omit | 1,342,177,248 | 1,342,176,256 | 1,073,741,824 | 8,585,467,648 |

The [audited capacities](../../bench/akita-opening-chain/results/sparse-levels/slots.csv) cover two upper trees and seven separately constructed local trees per run. Each omission saves 768 MiB of element storage for that tree. They need not coexist. The [first recorded peak](../../bench/akita-opening-chain/results/sparse-levels/watermarks.csv) was at the fraction cut or fraction processing in the six controls, then paired restoration in each omission run. The median process change from the dense control was 400,096,256 bytes. The earlier [8.03 GB comparison](O0075-paired-memory.md) had different run conditions and remains lower.

The [producer changes](../../bench/akita-opening-chain/research/sparse-levels/prepare.py) apply to the isolated direct-bins project. The [rotation](../../bench/akita-opening-chain/research/sparse-levels/rotation.py) checks the mode in every allocation record. The [Metal tests](../../bench/akita-opening-chain/results/sparse-levels/metal.log) passed 72 cases with four ignored. [F1540–F1550](../Akita/SparseLevels.lean) concern the tree identities, addressing and capacity. They give no guarantee on allocator behavior or peak memory in a different execution.
