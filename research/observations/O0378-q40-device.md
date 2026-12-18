---
id: O0378
from: [I0723, E05199, E05202, E05203, O0354, O0377]
keywords: [Qwen3-4B-Instruct-2507, Q40, H100, CUDA Graphs, registered weights, BF16, teacher forcing, KV cache, residual hash, gap]
---

# Checking the complete integer forward pass against two independent schedules

[Run 89](../../bench/akita-opening-chain/results/qwen3-4b/run89/audit.csv) uses one H100 80 GB HBM3 and the pinned BF16 checkpoint of [O0354](O0354-head.md). Device compilation and computation use the [worker](../../bench/akita-opening-chain/research/qwen3-4b/worker.py.in) and [CUDA audit](../../qwen3-4b-proof/device/audit.cu). The [bundle builder](../../bench/akita-opening-chain/research/qwen3-4b/job.py) records the prompts. Match the four CPU roots in the registered order. Network Volume read plus transfer to GPU of the 8,589,934,592 transformed bytes took 7.804 s or 1.101 GB/s. The four checks finished by 8.440 s. Neither is per response.

Run the [reader](../../bench/akita-opening-chain/research/qwen3-4b/audit.py) on the [log folder](../../bench/akita-opening-chain/results/qwen3-4b/run89). For each of eight 1,024-token sequences the 36 SHA-256 hashes of Q40 states in token order matched the earlier CPU run. So did the final directions and 1,023 greedy winners per sequence. The direction bank used 75–135 rows of 2,048. At most three of 74,752 rows per sequence needed an explicit predecessor improvement. The run included the Up corrections in both affected layers. The listed count in this audit uses positions 1–1,023 inclusive with zero-based indexing. The [offline price](O0377-screen.md) and winner hash use positions 0–1,022.

Generate three fresh continuations with an integer token-at-a-time implementation using a KV cache. On both long cases (24 prompt and 1,001 response tokens) the greedy IDs agree at every target with a full graph replay. Neither reaches a stop token. For the arithmetic question, use only the first 12 of the 20 diagnostic predictions for a stopped response. Further positions test arithmetic only.

Measure one warmup and five synchronized replays per long case using a separate prepared graph without audit copies. The median times are 224.050489 and 222.608657 ms. This includes full vocabulary selection, coarse screening and packing the candidate list. Input IDs are already resident. The binding, trace commitment, multiset tests, opening, upload and response transfer remain unmeasured here. At 1,500 predictions/s the remaining allowance ranges from 443.28 to 444.72 ms. The signed weights alone required four stacks and the device reported 20,420,820,992 bytes in use at this point during setup. Capacity and cost of all remaining stages must be measured together. Agreement pertains to the registered integer model, with no new general quality claim.
