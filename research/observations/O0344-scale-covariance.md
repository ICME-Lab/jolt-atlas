---
id: O0344
from: [I0637, O0337, O0339, O0341, O0342, F4315, F4316, F4318, F4321, F4342, F4343, F4344, F4345, F4346, F4347, F4348, F4349, F4350, F4351, F4352, E04562, E04563, E04564, E04565]
keywords: [fixed point precision, scale covariance, signed quotient, virtual word, tied vocabulary, Qwen3-4B-Instruct-2507, Qwen3.5-0.8B]
---

# Alignment by h−b predicts the aggregate list price

Use the [eight recorded histories per model](O0337-tied-quality.md) with 1023 predictions each. The two uses of the tied embedding are rounded from BF16 at b=10, 11 or 12 fractional bits. The output direction and gain have ten fractional bits. The transformer blocks, including recurrent updates, still run in floating point. Charge all positions for each precision, including changed winners. Varying the low word h changes the certificate for those same scores. It has no effect on their ranking.

## What is preserved

Under the assumptions of [ScaleCovariance](../Akita/ScaleCovariance.lean), multiplying the certified weight and radius by a, the query and steps by d, the score divisor by ad and the comparison base by a preserves all attainable signed high vectors. The last legal raw integer T becomes ad(T+1)−1. The new maximum ceiling is within one cell of width a. This proof allows negative scores and a negative maximum ceiling. It covers the step forecasts when the admissible set is unchanged.

Here the independently rounded weights, the separately rounded row norms, the states induced by those input embeddings and the cap can all deviate from the exact symmetry. Check the original step, retuning over the original domain, and retuning under the wider domain with the registered physical bounds. Use the same [two tails](O0328-gap-tails.md) and minimize the exact list over lower ceilings after the step choice. Four bytes per position pay for the ceiling. Each nonzero signed high costs five bytes. A negative high outside the ordered leaders needs eight additional bytes. These prices exclude all other application and native data.

| Model | Leaders | b10 h18 bytes | b12 h20 bytes | Sum of absolute differences | Positions with both counts equal |
|---|---:|---:|---:|---:|---:|
| 4B | 1 | 228178 | 228420 | 7676 | 7510 |
| 4B | 20 | 3492335 | 3493630 | 112447 | 2563 |
| 0.8B | 1 | 137552 | 137583 | 6259 | 7680 |
| 0.8B | 20 | 1859390 | 1856338 | 83020 | 3368 |

The [paired comparisons](../../bench/akita-opening-chain/results/qwen35-transfer/scale-pairs.csv) count equal positive and outsider counts. Matching counts do not imply identical vocabulary IDs. At the four settings above every individual history total differs by less than 1%. Large cancellations within histories matter, particularly for ordered lists. No position was dropped.

## The step domain matters

In the 4B b12 greedy case the original h16 costs 491811939 bytes. Widening to h20 while keeping the old step leaves 214994843. Retuning within the old cap gives 1897855. Enlarging the cap using the physical bounds brings it to 228420. In the 4B b12 ordered case, at h20, only two of eight histories fit the comparison limit of 262144 exact edges at the old cap. All eight fit at the new cap. At h18 only two fit even after extension. The [grid](../../bench/akita-opening-chain/results/qwen35-transfer/scale-price.csv) reconciles all 1276704 rows to the prior h16 controls.

## An additional charge per proof

As a sensitivity test take eight independent full-height 1024-padded proofs. Use the message layout of [the merged table](O0342-merged-words.md). Assume sufficient room alongside the rest of the trace, with 32 ordinary columns already paid for. For h of 17, 18, 19 and 20 take 128, 128, 256 and 512 total columns, with 24, 24, 28 and 30 count digits per wide slab and zero weight on any unused slab. A column has 65536 cells. Relative to 32 columns, the extra roots and descent cost 16·(2·(C−32)+48·(log₂ C−5)) bytes per lane. Extra trace terminal fields add 32·(C−32)/16 bytes. Charge four more shared bytes per possible high count unit at padded vocabulary size. This includes 36 or 60 bytes for the 24-digit cases on 4B or 0.8B.

| Model | b | Changed winners | Best h, one lane | Bytes | Best h, two lanes | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| 4B | 10 | 87 | 19 | 216409 | 19 | 295769 |
| 4B | 11 | 48 | 20 | 291646 | 19 | 386388 |
| 4B | 12 | 20 | 20 | 383556 | 20 | 538692 |
| 0.8B | 10 | 87 | 18 | 176432 | 18 | 214832 |
| 0.8B | 11 | 39 | 19 | 216859 | 19 | 296219 |
| 0.8B | 12 | 20 | 20 | 292719 | 19 | 392654 |

The [conditional minima](../../bench/akita-opening-chain/results/qwen35-transfer/scale-quality.csv) use the full eight-history greedy panel with the exact edge cap. Every selected row uses the extended domain. All ordered minima use h20. The changed-winner column compares against each continuous reference and omits no decision. It measures sensitivity to rounding. Task accuracy needs a separate evaluation. The table does not price model-specific width or padding transitions, algebra beyond the count table, commitment openings, device time or inference quality outside these histories. See [reproduction](../../bench/akita-opening-chain/research/qwen35-transfer/README.md).
