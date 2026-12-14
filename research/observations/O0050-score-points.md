---
id: O0050
from: [I0149, I0150, I0156, I0166, I0169, I0175, I0178, I0182, I0186, O0020, O0034, O0042, O0049]
keywords: [Qwen3-0.6B, attention, score gap, head index, range tree, common evaluation point, scalar messages]
---

# Several layers in each range tree get the same score coordinates

In the [wideall runs](../../bench/akita-opening-chain/results/wideall/compare.csv) the separate gap proofs in [the packed calls](../../bench/akita-opening-chain/research/qwen-fold/packed.inc) receive the low bits of the terminal point. The 8T²-word gap blocks have equal length within a given request. Consequently every such block of the same tree receives the identical 2 log₂(T) + 3 coordinates. The [gap reduction](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) still sends one total and 32 final elements per layer. It uses two more elements per round per layer.

| Example | Padded height | Layers per tree with gap calls | Gap bytes | All attention arithmetic bytes | Gap generation ms | Gap verification ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| p54 | 64 | 8, 16, 4 | 26,432 | 250,368 | 42.03 | 1.44 |
| p216 | 256 | 16, 12 | 28,224 | 308,032 | 146.91 | 3.10 |
| p1001 | 1024 | 2, 2, 8, 8, 8 | 30,016 | 342,752 | 572.34 | 9.75 |

Times use the instrumented generation and verification processes on the M3 Pro. Gap bytes are the fixed message counts for the exercised heights, including all 28 layers and 16 heads. The [large-case checks](../../bench/akita-opening-chain/results/wideall/rejections.csv) exercise these boundaries. The high address weights, the selected key in each row, the values of the queries and the keys themselves can differ. The coordinate equality says nothing about those values.
