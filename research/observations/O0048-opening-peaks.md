---
id: O0048
from: [I0171, I0172, I0175, I0178, O0041, O0045]
keywords: [Qwen3-0.6B, Akita, prover memory, combined opening, pair products, checkpointing, cyclic comparisons]
---

# The schedule of the last opening changes which allocation sets the peak

On the shared M3 Pro, [matched.py](../../bench/akita-opening-chain/research/causal/matched.py) ran each format in each position of three cyclic orders. Each position used wiki00 followed by p1001. These have 1 and 1,001 predictions at 1,024 rows. The same Rust and Metal executable used the full held projections. Every public file matched its stored counterpart. [The aggregation](../../bench/akita-opening-chain/research/causal/rotation.py) checks the order and records the medians and the wall-time range for each group. Treat small differences as descriptive. These are local, mixed CPU and GPU measurements.

| Rotation | Variant | Packet B on p1001 | Prover s on p1001 | Peak B on p1001 | Peak B on wiki00 |
|---|---|---:|---:|---:|---:|
| [Opening groups](../../bench/akita-opening-chain/results/one-root/medians.csv) | reciprocals | 1,173,286 | 61.92 | 5,829,608,064 | 5,045,501,248 |
| | batched | 1,098,507 | 61.73 | 5,743,395,584 | 4,928,847,168 |
| | single | 1,024,180 | 61.92 | 6,269,897,088 | 5,903,778,688 |
| [Shared roots](../../bench/akita-opening-chain/results/multiple-roots/medians.csv) | late | 934,031 | 61.74 | 5,643,223,616 | 4,848,369,088 |
| | split | 836,633 | 61.88 | 5,778,571,584 | 4,915,723,648 |
| | joined | 762,387 | 61.68 | 6,236,539,072 | 5,774,443,520 |
| [Wider trees](../../bench/akita-opening-chain/results/checkpoint/medians.csv) | split | 836,633 | 61.79 | 5,748,900,416 | 4,914,560,384 |
| | retain | 766,633 | 61.97 | 5,996,320,256 | 5,835,787,904 |
| | wide | 766,633 | 62.49 | 5,671,928,512 | 4,887,969,408 |

[The original five groups](../../bench/akita-opening-chain/results/one-root/matched.csv) move from three openings to two and then one. Only the last transition raises both median peaks. The [shared-root rotation](../../bench/akita-opening-chain/results/multiple-roots/matched.csv) changes shared arithmetic and then the opening arrangement separately. Joining the openings on p1001 saves 74,246 bytes while keeping more witnesses alive. The peak grows by 457,967,488 bytes between these medians. The [wide-tree rotation](../../bench/akita-opening-chain/results/checkpoint/matched.csv) compares two ways to produce exactly the same wide-tree transcript. Regenerating the pairs saved 324,391,744 bytes on p1001 and 947,818,496 bytes on wiki00. Both medians rose by about half a second. A count of field elements alone cannot predict either peak.
