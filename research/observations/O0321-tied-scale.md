---
id: O0321
from: [I0591, I0614, I0615, F4091, F4170, F4171, F4175, F4176, F4177, F4178, F4179, F4180, F4181, F4182, F4183, O0294, O0313, O0320, E04375, E04382, E04385, E04386, E04387, E04390, E04391]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, Qwen3-0.6B, tied vocabulary, complete embedding, fixed point, projection error, exact top twenty, signed byte, tail cost]
---

# A byte fits every tied row but may be needed far too often

## Bounds from the complete tensors

The [sliced weights](../../bench/akita-opening-chain/results/qwen35-transfer/tied-ranges.csv) check the last gain and 768 example rows per model. The [full embedding ranges](../../bench/akita-opening-chain/results/qwen35-transfer/cover-ranges.csv) then supply all text vocabulary rows at those same revisions. The final gains include the Qwen3.5 offset. With ten fractional bits they peak at 15,680, 9,984 and 6,464. Combining the [squared direction bound](../Akita/SquaredRadius.lean) with these gains gives ceilings A of 514,068,800, 517,540,608 and 211,922,240 for the gained norm. No sampled activations enter A.

For each weight grid W = floor(2ᵇ W_BF16 + 1/2), keep the gain at Q10. Each R below is the maximum of ceil(‖Wᵢ‖₂). E is 16 at width 1,024 and 26 at width 2,560. Let U = 2^(10+b). Choose the largest M ≤ 1,024 with 2R(M+E)+U/8,192 < 2²³. The index is ceil(A/((M−E)8,192)). The [construction](../Akita/TiedScale.lean) permits a step this many grid units or more, up to index 256. An input with smaller norm may use less. The index, norm limit and distance limit together suffice to construct an admissible auxiliary row. The actual distance is certified separately. The [reported errors](../../bench/akita-opening-chain/results/qwen35-transfer/cover-summary.csv) are relative Frobenius errors over the entire embedding tensor after rescaling.

| Model and rows | b | R | Rows above 2,048 | M | Index | Error |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B · 151,936 | 10 | 1,414 | 0 | 1,024 | 63 | 0.993% |
| | 11 | 2,828 | 35,028 | 1,024 | 63 | 0.513% |
| | 12 | 5,655 | 147,742 | 725 | 89 | 0.229% |
| 4B · 151,936 | 10 | 1,644 | 0 | 1,024 | 64 | 1.317% |
| | 11 | 3,288 | 127,044 | 1,024 | 64 | 0.684% |
| | 12 | 6,575 | 147,978 | 611 | 108 | 0.331% |
| 0.8B · 248,320 | 10 | 1,083 | 0 | 1,024 | 26 | 1.451% |
| | 11 | 2,165 | 1 | 1,024 | 26 | 0.750% |
| | 12 | 4,330 | 244,484 | 952 | 28 | 0.372% |

These are component bounds for a possible registration. They do not assert that the current reader permits a new grid, signed range, trace width, score magnitude, edge budget or model.

## Displacement frequency

The [panel](../../bench/akita-opening-chain/results/qwen35-transfer/cover-probes.csv) fixes H and evaluates every vocabulary row. It uses four normalized embedding rows, four rotated rows and four seeded Gaussian directions per model. Only 0.6B also has nine live final directions at indices 0,125,…,1000 in the verified long vector. The latter reproduce the Q10 raw leaders and scale indices. The reference is the original BF16 weights and physical gain multiplied against the same integer H in FP64, with the same output rounding unit and lower-ID priority. The quantized products use integral operands with an absolute sum below 2⁵³. The direct integer calculation checks the first and last row per chunk. Shared counts measure unordered intersection with the reference. Tied input embeddings, upstream activations, decoding feedback and end-to-end language quality are unchanged inputs or outside this test.

[Totals](../../bench/akita-opening-chain/results/qwen35-transfer/cover-lists.csv) below use the histogram predictor from [the earlier control](O0294-readout-grid.md). Count five bytes for each nonzero signed high word, plus eight per negative outsider. Leaders are negative but need no additional score. Headers, exact leader records and other protocol data are separate. The panel includes deliberately extreme alignments. It is too small and unrepresentative to predict an average packet size.

| Panel | b | Winner matches | Shared in top 20 | Greedy bytes | Top 20 bytes |
|---|---:|---:|---:|---:|---:|
| 0.6B live | 10 | 9/9 | 177/180 | 10,138 | 22,228 |
| | 11 | 9/9 | 179/180 | 17,232 | 78,714 |
| | 12 | 9/9 | 180/180 | 114,928 | 595,284 |
| 4B synthetic | 10 | 12/12 | 235/240 | 251,796 | 372,182 |
| | 11 | 12/12 | 237/240 | 2,665,525 | 2,739,231 |
| | 12 | 12/12 | 237/240 | 9,846,978 | 11,121,068 |
| 0.8B synthetic | 10 | 12/12 | 231/240 | 205,625 | 52,079 |
| | 11 | 12/12 | 235/240 | 1,693,187 | 284,526 |
| | 12 | 12/12 | 239/240 | 4,139,854 | 2,968,640 |

There are two different bottlenecks. In the aligned 4B Q11 row11 greedy case at the largest allowed step, 151,888 words have positive high parts and only the winner has a negative one. On the 4B Q11 top-twenty panel, 210,252 negative entries and only 1,575 positive entries occur in total. A smaller sufficient threshold can help the first distribution. It can never reduce the second distribution's negative count for fixed C. A finer embedding should be assessed with the proof of its comparison rule. No GPU timings or whole-model rankings are inferred here.

See the [recipe](../../bench/akita-opening-chain/research/qwen35-transfer/README.md).
