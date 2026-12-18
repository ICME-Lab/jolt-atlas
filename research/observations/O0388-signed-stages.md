---
id: O0388
from: [I0735, O0387, E05265, E05270, F5515, F5516, F5517, F5518, F5519]
keywords: [CUDA, Qwen3-4B-Instruct-2507, H100, ring product, signed inner commitment, response, packing, GPU prover]
---

# Three signed Akita kernels save about 115 ms per history

[Run 100](../../bench/akita-opening-chain/results/qwen3-4b/run100/warmed.csv) uses the run 98 joined schedule and aligned suffix tiles throughout. Each process first submits history and space, then three history requests with one upload and one wait each. The [packet digests](../../bench/akita-opening-chain/results/qwen3-4b/run100/packets.sha256) match the run 98 control in every process. The independent [reader](../../bench/akita-opening-chain/results/qwen3-4b/run100/reader.log) accepted both combined packets. The measurements apply to one H100 80GB HBM3, CUDA 13.2, 1024 slots with 1001 predictions. Registration and graph construction precede timing.

| Variant | Median ms | Predictions/s | Device bytes |
|---|---:|---:|---:|
| Aligned control | 1326.560 | 754.58 | 60259565568 |
| Split matrix | 1281.430 | 781.16 | 60272148480 |
| Split with large scratch | 1279.415 | 782.39 | 61327015936 |
| Signed response | 1280.258 | 781.87 | 60259565568 |
| Centered packing | 1315.760 | 760.78 | 60259565568 |
| All three | 1211.885 | 825.99 | 60272148480 |
| All three with large scratch | 1209.807 | 827.41 | 61327015936 |
| Repeated control | 1327.711 | 753.93 | 60259565568 |
| All three with occurrence cache, uninstrumented native path | 1186.935 | 843.35 | 74230792192 |

The [experimental patch](../../bench/akita-opening-chain/research/qwen3-4b/signed-root.patch) includes a direct int16 loader across all arms. The first eight use graph nodes reading the GPU global timer. Read out only after the proof. The stage intervals below overlap their enclosing totals. They include one response trial per root on the recorded medians.

| Stage | Control ms | All three ms |
|---|---:|---:|
| Inner commitment, early trace | 103.747 | 53.982 |
| Inner commitment, histogram | 6.43 | 3.40 |
| Response, early trace | 18.88 | 8.19 |
| Response, model | 62.62 | 24.50 |
| Packing, early trace | 5.09 | 2.19 |
| Packing, model | 20.19 | 8.62 |
| Entire first level | 173.09 | 109.25 |
| Entire opening | 210.05 | 146.79 |

The model split is unnecessary for a registered deployment and would fail the simple two-residue bound. The current implementation keeps that original setup. The changes preserve the same reader, claims and 265632 history bytes. Other packets, longer requests, rejection sampling with different trial counts and the time distribution across machines need independent controls.
