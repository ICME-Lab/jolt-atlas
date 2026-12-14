---
id: O0017
from: [I0153, I0141, O0016]
keywords: [Qwen3-0.6B, signed blocks, Akita, peak memory, shared buffers, retained projections, transcript equality]
---

# Sharing the signed attention table reduced the observed peak on both long requests

The proof and both application reads used the same low words on an M3 Pro with four Rayon workers, the public Q10 requests and partial Metal acceleration of [O0016](O0016-tree-cost.md). The [borrowed sources](../../bench/akita-opening-chain/research/qwen-fold/qa_source.rs) and the earlier owned sources had identical coefficient values at all three heights, including the signed extremes. In both comparisons all 16 public files matched per request and verification succeeded in a separate process.

| Request | Duplicate bytes removed | [Owned / shared](../../bench/akita-opening-chain/results/shared-qa/full/paired.csv) peak GB | [Shared without retained projections](../../bench/akita-opening-chain/results/shared-qa/direct/paired.csv) peak GB | Owned / shared / direct s |
|---|---:|---:|---:|---:|
| p54 | 56,885,248 | 2.24 / 2.19 | 2.18 | 10.42 / 9.87 / 9.07 |
| p216 | 249,561,088 | 3.28 / 3.08 | 3.07 | 20.45 / 20.29 / 20.59 |
| wiki00 | 1,350,565,888 | 8.62 / 6.98 | 8.10 | 76.97 / 76.47 / 78.28 |
| p1001 | 1,350,565,888 | 10.32 / 7.74 | 8.05 | 83.52 / 82.78 / 85.01 |

The exact byte count follows from the table layout. The process peak includes all other allocations. In particular the observed changes on both long requests exceed the eliminated payload. They cannot all be attributed to that allocation. Disabling 84 retained projections removed about 235 MB of further payload on each long request, yet both observed peaks increased. The direct path ran in reverse order and overlapped some Lean compilation. These are single local runs. They give no causal estimate of speed or CUDA memory use.
