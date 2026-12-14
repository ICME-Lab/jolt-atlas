---
id: O0016
from: [I0152, O0014, O0015]
keywords: [Qwen3-0.6B, GKR, endpoint reuse, range proof, memory footprint, transcript equality, prover time]
---

# Reusing endpoints reduced tree time while process peaks moved in both directions

The [paired measurements](../../bench/akita-opening-chain/results/endpoints/paired.csv) used the same M3 Pro, four Rayon workers and partially Metal-accelerated Q10 prover as [O0015](O0015-interval-transport.md). Each of four requests reproduced all 16 public files, including the three opening files, the reductions and the signed commitments. The independent verifier accepted each proof. The tree time below sums the residual tree time, the attention range phase including weighted bin assembly, and the fraction phase. These are cold single runs at different times.

| Case | Tree s before → after | Whole process s before → after | Process peak GB before → after |
|---|---:|---:|---:|
| p54 | 1.44 → 0.82 | 10.29 → 10.42 | 2.23 → 2.24 |
| p216 | 6.19 → 3.43 | 22.90 → 20.45 | 3.32 → 3.28 |
| wiki00 | 37.60 → 16.87 | 97.61 → 76.97 | 9.74 → 8.62 |
| p1001 | 40.71 → 17.16 | 105.56 → 83.52 | 9.39 → 10.32 |

Although [I0152](../intents/I0152-tree-endpoints.md) saves a 224 MiB allocation at the largest scalar leaf, it does not establish which phase sets the peak or a consistent process memory saving. On p1001 two readers still hold identical low-word content in separate allocations by the time the attention commitment is made. The timings characterize these configurations only. They do not compare the implementation with CUDA FlashProve.
