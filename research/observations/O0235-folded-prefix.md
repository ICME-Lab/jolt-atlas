---
id: O0235
from: [I0001, I0404, I0435, I0443, I0457, I0458, I0481, I0521, I0522, I0523, F2963, F3018, F3020, F3021, F3128, F3507, F3516, F3517, F3518, F3519, F3520, F3521, F3522, F3523, O0169, O0177, O0178, O0234, E03681, E03683, E03684, E03685, E03688]
keywords: [Qwen3-0.6B, BF16, absolute product Gram, saturation, register cap, field width, prefix]
---

# The uncapped FFN fits the prefix lift even at output 35

Use all 28 layers of the pinned Qwen3-0.6B BF16 model and the [folded integer units](../intents/I0523-folded-prefix.md). No inference input is involved. The table gives maxima of sufficient upper bounds over every layer and output. For virtual rows take the worse of Gate exponents 16 and 18. Use f=8 for the ordinary activation. Here h gives R=32·2^h, p gives attention mass 2^p and the prefix is in units D=2^(12+p) per Q10 count.

| FFN | h | Up exponent | f | p | Maximum bound in prefix units | Outputs beyond signed 64-bit per setting |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 8 | 26 | 8 | 20 | 12878514232391368704 | 1 |
| Ordinary | 10 | 26 | 8 | 20 | 12839322882375942144 | 1 |
| Virtual | 8 | 18 | 8 | 16 | 2413766977969911954 | 0 |
| Virtual | 8 | 20 | 8 | 18 | 3219606253330365820 | 0 |
| Virtual | 8 | 20 | 10 | 20 | 12878307644062724141 | 1 |
| Virtual | 8 | 22 | 8 | 20 | 12878419449481788991 | 1 |

The largest value of each setting is at layer index 27, output 35. Individual norm bounds suffice below the signed limit for all but 26 of the 286720 tests. Recompute those 26 with the [product Gram](../intents/I0457-ffn-gram.md) plus the exact rounding allowances. Every bound then fits 17293822569102704580 under the stated norm and interval hypotheses. This reopens the [previous exception](O0177-ffn-gram.md) for a changed residual rule and new registered matrices. The earlier [one-sided result](O0178-signed-gate.md) still concerns its original quotient. The present proof does not change the width of machine accumulators.

The maximum Q/K energy bound after multiplying by 32 and adding 4295 is 1547408919982631. The O bound including 2²⁰ mass is 225252531285000192. For h≤10 in this grid the tied final gain times H fits a signed i32 with maximum bound 514084480. The direct rounded FFN product reaches an i32 bound of 1996311287. A raw virtual Up projection can exceed an i32. The largest individual virtual SiLU times Up bound is 2093280173081045. Each conclusion uses a real upper bound on the magnitude of a corresponding integer, independent of actual task statistics.

See the [audit procedure](../../bench/akita-opening-chain/research/folded-prefix/README.md), [532 folded matrices](../../bench/akita-opening-chain/results/folded-prefix/weights.csv), [QKV and O](../../bench/akita-opening-chain/results/folded-prefix/heads.csv), [tied head](../../bench/akita-opening-chain/results/folded-prefix/tied.csv), [ordinary](../../bench/akita-opening-chain/results/folded-prefix/direct.csv), [capped](../../bench/akita-opening-chain/results/folded-prefix/virtual.csv), [uncapped](../../bench/akita-opening-chain/results/folded-prefix/uncapped.csv) and [refined outputs](../../bench/akita-opening-chain/results/folded-prefix/refined.csv). The conditions require checked H, common mass and correct registered model reads. They do not imply comparable logits, arithmetic accuracy, coverage of all X, a complete inference proof or timings.
