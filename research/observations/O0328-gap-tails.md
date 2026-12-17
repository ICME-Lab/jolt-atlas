---
id: O0328
from: [I0591, I0615, I0618, I0621, O0294, O0321, O0324, O0327, F4241, F4242, F4243, F4244, F4245, F4246, E04438, E04442, E04443, E04444, E04445]
keywords: [vocabulary, two-tail histogram, score gap, exact outsiders, Qwen3-0.6B, Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, projection grid]
---

# A two-sided price selects shorter vocabulary lists on all 15 histories

Take the pinned [run 69 directions](O0316-public-prefix.md) and recompute every exact score at the original Q10 precision. Keep the original leader order, rounding and thresholds. Select only the auxiliary step with [two signed updates](../intents/I0621-two-tails.md) before calculating the short product. These are local exact-arithmetic comparisons. There is no timed CUDA result in this test. The output lists carry the same high corrections at five bytes each and exact outsiders at eight additional bytes. The fixed tile counts, leader table, step bytes and all other parts of a proof are excluded.

## Which tails move?

The [four policies](../../bench/akita-opening-chain/results/qwen35-transfer/tails-summary.csv) are the former 257th-gap rule, a two-sided cost at 13 per negative row, a heavier penalty of 65 and the upper-envelope cost at 13. The middle two forecast e₀=ceil(√(width/12)). For each step the [asymmetric envelope](../Akita/GapTails.lean) uses a positive threshold of 65,536 and a negative threshold of twice the certified maximum error times the radius. The minimum forecast need not minimize the actual cost. The true per-row price stays the same for each choice.

| 1,001-target greedy vector | Positive edits | Exact outsiders | List bytes |
|---|---:|---:|---:|
| Prior | 208,301 | 8,361 | 1,155,203 |
| Both | 1,833 | 11,056 | 157,898 |
| Edge-sensitive | 9,749 | 10,039 | 184,257 |
| Upper envelope | 26,438 | 9,505 | 260,760 |

On this vector every [individual length](../../bench/akita-opening-chain/results/qwen35-transfer/tails-steps.csv) decreases with the byte-priced two-sided rule. In all there were 18 original frames, with [three repeated projections](../../bench/akita-opening-chain/results/qwen35-transfer/tails-copies.csv). Across 4,267 targets in the 15 distinct inputs 4,134 lengths decrease, 53 increase and 80 tie. The new total is smaller on all 15. In p1001 it falls from 1,072,508 to 63,820, and on the constant input from 966,661 to 20,173. Under ordered top twenty it falls from 317,448 to 213,586 on 151 targets and from 2,802,037 to 2,500,542 on 1,024. The latter evaluation has a mismatching response. Its 179,824 negative rows include all 20,480 leaders. This fits the 262,144-edge budget on this request. Other inputs with many ties could exceed it.

The [old checks](../../bench/akita-opening-chain/research/qwen35-transfer/README.md) reproduce each prior step, ordered leader, exact score and positive and negative count. The 256 adversarial small histogram cases include zero radii, signs at zero and both sides of tied thresholds. Floating point is used for exact integer dot products only after bounding the sum of absolute products below 2⁵³. The first and last rows are independently recomputed in integers. The forecast has no role in accepting an omitted row.

## Other models

Use the same twelve synthetic directions and complete pinned BF16 tied tables as in [O0324](O0324-lower-ceiling.md). Gain is Q10 and weights below are rounded directly to Q11. All 216 old model, precision, direction and policy list costs agree. The two-sided rule reduces all 18 aggregate panel costs at the three weight precisions, with some individual regressions.

| Q11 aggregate | Prior bytes | Both bytes | Prior outsiders | Both outsiders |
|---|---:|---:|---:|---:|
| 4B greedy | 2,665,525 | 1,978,112 | 87,210 | 24,654 |
| 4B top twenty | 2,739,231 | 984,443 | 210,012 | 54,176 |
| 0.8B greedy | 1,693,187 | 1,689,984 | 2,369 | 2,638 |
| 0.8B top twenty | 284,526 | 284,101 | 11,107 | 10,722 |

The earlier lowered ceiling remains relevant to aligned directions even after changing the step. The synthetic rows do not represent production hidden states or measure language quality. The projections and original costs constrain only the output calculation. End-to-end time, native opening lengths, edge work, CUDA occupancy and other architectures require separate tests.
