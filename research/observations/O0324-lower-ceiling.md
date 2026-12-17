---
id: O0324
from: [I0591, I0615, I0618, F3951, F4183, F4202, F4203, F4204, F4205, F4206, O0321, E04406, E04408, E04409, E04411]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, Qwen3-0.6B, exact winner, score threshold, negative tail, weighted interval, signed displacement]
---

# Lowering the ceiling removes one tail

Hold the exact scores fixed on the [same complete embedding tensors and directions](O0321-tied-scale.md). For k exact leaders the bill is 5 bytes for each positive high digit, 13 for each negative, less 8k. A negative outsider requires an exact score. On a fixed step, [F4202–F4206](../Akita/LowerCeiling.lean) allow us to lower the comparison ceiling to a breakpoint. This may increase the number of exact edges. Nothing changes the leaders, quantized logits or ordered top twenty.

All 6,762 [step cases](../../bench/akita-opening-chain/results/qwen35-transfer/ceiling-steps.csv) check both the earlier five controls where applicable and a separate feasibility criterion. The solver also agrees with exhaustive integer search on 500 small examples including ties. In six cases even the smallest projected score plus its error exceeds the highest allowed ceiling. A proof would have to carry every score under this rule.

## Two distinct choices

For the 4B Q11 embedding on the aligned direction row11, at step 256 × 8,192 the original ceiling 130,881 gives 151,888 positive and one negative. Choosing 46,231 gives 79 positive and 337 negative. The list falls from 759,445 to 4,768 bytes with 336 extra exact products. On all twelve greedy Q11 directions at their histogram steps the totals fall from 2,665,525 to 1,153,037. At the same twelve top-twenty steps both totals are 2,739,231.

The [larger panel](../../bench/akita-opening-chain/results/qwen35-transfer/ceiling-lists.csv) also varies the step. The original and lowered columns each minimize independently on that same finite panel per direction. Only the ceiling search at a fixed step is exact. The ordinates below are list bytes summed across the panel. Add four bytes per prediction if always sending a signed 32-bit ceiling. A proof with no extra scalar can use the original column by changing the step alone.

| Model and panel | Fraction bits | Greedy original | Greedy lowered | Top 20 original | Top 20 lowered |
|---|---:|---:|---:|---:|---:|
| 0.6B live × 9 | 10 | 1,629 | 1,629 | 17,731 | 17,721 |
| | 11 | 9,752 | 9,722 | 77,800 | 77,760 |
| | 12 | 95,315 | 76,242 | 445,856 | 445,793 |
| 4B synthetic × 12 | 10 | 221,197 | 66,644 | 219,405 | 219,395 |
| | 11 | 1,991,331 | 478,796 | 995,897 | 995,833 |
| | 12 | 3,862,241 | 2,513,186 | 3,931,935 | 3,446,564 |
| 0.8B synthetic × 12 | 10 | 198,610 | 9,903 | 43,236 | 43,215 |
| | 11 | 1,689,767 | 73,491 | 282,989 | 173,865 |
| | 12 | 4,107,643 | 843,333 | 2,695,265 | 1,233,979 |

For 4B top twenty at Q11, the 64-byte saving leaves just 16 bytes after the proposed header. The two additional exact outsiders matter as well. For 0.8B at Q11 the same budget leaves 109,076 bytes. For 0.6B live greedy Q10 the previous histogram cost was 10,138. Search over steps alone accounts for the entire improvement to 1,629. It seems worth attempting a cheap predictor on the exact logits that avoids multiplying the whole embedding by many auxiliary inputs. The synthetic result cannot predict end-to-end quality or proving time. The [script](../../bench/akita-opening-chain/research/qwen35-transfer/ceiling.py) does not change any device protocol.
