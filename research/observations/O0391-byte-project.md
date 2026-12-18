---
id: O0391
from: [I0739, O0357, O0390, F5531, F5532, F5533, F5534, E05281]
keywords: [H100, Qwen3-4B-Instruct-2507, CUDA, byte GEMM, projection, tensor core, memory]
---

# Two exact byte projections save about 62 ms per proof

[Run 102](../../bench/akita-opening-chain/results/qwen3-4b/run102/warmed.csv) uses one H100 80GB HBM3, the signed Akita stages and the compact live slab of [O0390](O0390-live-slab.md). Each process submits history, space and three more history requests. The following are the final-three medians, in ms per complete proof of 1001 predictions over 1024 slots. Each repeated arm starts a new process.

| Projections | Whole ms | Forward ms | Device bytes |
|---|---:|---:|---:|
| Original | 1184.842 / 1189.154 | 222.502 / 223.843 | 54903439360 |
| Dual evaluation | 1211.081 | 248.023 | 54907633664 |
| QKV only | 1169.496 | 207.559 | 54905536512 |
| Gate and Up only | 1133.873 | 174.438 | 54905536512 |
| Both, dynamic | 1123.981 / 1123.634 | 160.373 / 160.394 | 54907633664 |
| Both, persistent weights | 1120.158 / 1119.351 | 154.828 / 154.780 | 59628322816 |

The [device change](../../bench/akita-opening-chain/research/qwen3-4b/byte-gemm.patch) multiplies four signed byte-plane pairs, corrects the low-byte biases using row sums and restores the sparse weight edits. In the dual path the full binary64 computation checks every raw product before the original nonlinear steps. This covers 36 × 1024 × (6144 + 2 × 9728) = 943718400 entries per request. All [18 saved packets](../../bench/akita-opening-chain/results/qwen3-4b/run102/packets.sha256) match their earlier registered counterparts. The [independent reader](../../bench/akita-opening-chain/results/qwen3-4b/run102/reader.log) accepts both dynamically packed cases.

Take the dynamic version at 890.6 to 890.9 predictions/s. The extra 4720689152 bytes of persistent storage buy only about four ms here. The two largest remaining measured stages are the lookup and range proofs at about 341 and 204 ms. Even a free forward pass would leave this configuration above the 667.33 ms stretch target.
