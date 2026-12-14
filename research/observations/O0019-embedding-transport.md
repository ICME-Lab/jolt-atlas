---
id: O0019
from: [I0155, F0751, O0008, O0015, O0018]
keywords: [tied embeddings, tagged projection, repeated tokens, zero padding, communication cost, Qwen3-0.6B]
---

# One linked scalar replaced a full input table on seven requests

The [paired measurements](../../bench/akita-opening-chain/results/linked/projection.csv) compare the Q10 Qwen3-0.6B greedy proofs of [I0155](../intents/I0155-embedding-link.md) with the [weighted protocol](../intents/I0154-weighted-rounds.md). Both use one registered model, the same 28 layers and 448 attention heads, and the same Akita catalogs. The public IDs, bit data, state and attention side files match by hash. All scores match their original byte suffix.

| Request | Input rows | Distinct IDs | Padding rows | Predictions | Removed input bytes | Net saving in packet | Net saving with shuffle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p54 | 54 | 35 | 10 | 17 | 110,592 | 110,441 | 55,719 |
| p54-jp | 26 | 18 | 38 | 11 | 53,248 | 53,040 | 24,758 |
| wiki00 | 1,024 | 365 | 0 | 1 | 2,097,152 | 2,096,910 | 1,056,068 |
| p1001 | 1,024 | 132 | 0 | 1,001 | 2,097,152 | 2,097,310 | 1,070,653 |

The main reduction grew by 16 bytes. Both tree lengths stayed fixed. The other differences are changes in the encoded lengths of three Akita openings. The verifier no longer reads an input vector of 1,024 signed words per active position. The prover still creates that vector. The remaining score hints cost four bytes per prediction. The [transport calculation](../../bench/akita-opening-chain/research/causal/projection.py) recompresses the score file with the same shuffle codec. It counts all other changed files at full length.

The [independent verifier](../../bench/akita-opening-chain/results/linked/portable.csv) ran without Metal or model matrices. The [p54 residual test](../../bench/akita-opening-chain/results/linked/relations.log) computed the transmitted value separately from the original signed inputs. It then regenerated the reduction after altering the scalar by one, by the weight of one live coordinate and by the weight of one padded coordinate. The three reductions failed at the residual terminal equation. These tests perturb the claim, leaving the committed data fixed. See the [packet rejection cases](../../bench/akita-opening-chain/results/linked/rejections.csv) and [replay instructions](../../bench/akita-opening-chain/research/causal/README.md#check-the-linked-input-projection).

The [one-run process measurements](../../bench/akita-opening-chain/results/linked/compare.csv) are diagnostics on an M3 Pro, with some runs overlapping checks or compilation. They cannot establish a timing improvement or GPU parity. The 1,001 predictions certify the chosen prefix. No end-of-sequence claim is added. This experiment excludes the separate representative cover. It does not establish a global security bound or hiding.
