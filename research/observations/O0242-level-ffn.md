---
id: O0242
from: [I0001, I0432, I0443, I0523, I0532, I0533, F3020, F3523, F3574, F3578, F3584, F3585, O0235, E03732, E03737, E03740]
keywords: [Qwen3-0.6B, fixed history, multi-level product, virtual SwiGLU, total level, relative norm, signed bound, quantization]
---

# A three-level FFN improved local output error even at a shorter accumulator scale

Take the archived Q10 values just after attention on p1001. At each layer restore its own input and normalize the scaled state with the [discrete radius](../intents/I0521-discrete-radius.md) at h=8. Keep the same folded raw Gate at g=18 in every arm. The reference uses its unrounded activation at that address, continuous folded Up on the actual H and BF16 Down. Use zero below −16 and identity above 16. Among 88080384 Gate inputs, 26405 were outside this central interval. The largest absolute address was 69119631. This is an important cost for any dense proof table.

The [integer treatment](../intents/I0533-level-ffn.md) applies the coefficient rule to every hidden unit. For E the prefix multiplier per Q10 unit is 2ᴱ. Parameters u,d,f are the three base exponents. Compare all 29360128 real outputs per treatment before any further rounding. Pooled relative error is the Euclidean norm of the displacement divided by the norm of all reference coordinates. Median and largest use that ratio separately on each layer. Percentages below use radix 8 for L>0.

| E | u,d,f | L | Pooled | Median | Largest |
|---:|---|---:|---:|---:|---:|
| 20 | 8,8,6 | 0 | 3.6542% | 6.8576% | 8.9232% |
| 20 | 6,6,4 | 2 | 0.3010% | 1.1696% | 2.1833% |
| 22 | 9,9,6 | 0 | 1.9376% | 3.5696% | 4.6523% |
| 22 | 7,7,4 | 2 | 0.1279% | 0.3473% | 0.6598% |
| 24 | 9,10,7 | 0 | 1.0474% | 2.6871% | 4.0911% |
| 24 | 9,9,5 | 1 | 0.2542% | 0.5013% | 0.7110% |
| 24 | 8,8,4 | 2 | 0.0582% | 0.1377% | 0.2645% |
| 26 | 10,10,8 | 0 | 0.9743% | 1.7104% | 2.2394% |
| 26 | 9,9,4 | 2 | 0.0291% | 0.0778% | 0.1520% |
| 28 | 10,12,8 | 0 | 0.3270% | 1.1920% | 2.0045% |
| 28 | 9,9,6 | 2 | 0.0237% | 0.0480% | 0.0790% |
| 32 | 12,12,10 | 0 | 0.2452% | 0.4287% | 0.5600% |

Every L>0 arm fit the direct prefix cap at every output. For E=24 and L=2 the largest bound is 152243634336770006. The observed base Up reaches a 16-bit signed contract and Down needs nine bits. Each side adds two three-bit low planes. At E=32 and L=0 one output in layer 27 missed the direct bound. The [earlier refined bound](O0235-folded-prefix.md) used a different registered code with column shifts. This failure alone says nothing about an actual overflow.

The treatment spends more matrix work and changes both weight and activation precision. Comparisons at equal E isolate the total scale budget, without equalizing storage or runtime. The smaller coefficient is promising for a common prefix if the attention procedure can reach the same scale. These data do not test downstream token probabilities or answer quality.

See [procedure](../../bench/akita-opening-chain/research/level-ffn/README.md), [inputs](../../bench/akita-opening-chain/results/level-ffn/inputs.csv), [layers and output digests](../../bench/akita-opening-chain/results/level-ffn/layers.csv) and [all 26 settings](../../bench/akita-opening-chain/results/level-ffn/summary.csv).
