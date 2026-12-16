---
id: O0231
from: [I0432, I0501, I0509, I0513, I0515, F3430, F3432, F3454, F3455, F3468, F3469, O0223, O0224, O0229, E03644, E03645]
keywords: [Qwen3-0.6B, full history, adaptive divisor, rank switch, NAF, normalization quality, first token, paired resampling]
---

# A separable switch confines all wide denominators to the first token in the r20 panel

Use the [same 64 complete histories](O0224-norm-history.md) and all 17375 supplied targets. Recompute the r20 trajectory from the beginning for each of seven rules. There are 22956 input positions and 1308492 hidden or final normalization rows in each run. Old uses the unchanged r20 rule here. Its denominator differs from the old Q10 calculation on the ten saved inputs. The alternative rules operate on recomposed integers with the original registered gains.

| Rule | q above 65536 | q below 65536 | Index bytes | BF16 top changes | Target matches | NLL minus old | Paired 95 percent interval |
|---|---:|---:|---:|---:|---:|---:|---|
| Old | — | — | 0 | 176 | 16525 | 0 | — |
| Upper | 1307797 | 0 | 167971456 | 182 | 16537 | −0.000150 | [−0.000530,+0.000222] |
| Lower | 26150 | 1281166 | 3920640 | 189 | 16535 | +0.000075 | [−0.000310,+0.000460] |
| Dense | 3200 | 0 | 409600 | 178 | 16535 | +0.000198 | [−0.000164,+0.000555] |
| Nonadjacent | 3264 | 0 | 1245184 | 193 | 16533 | +0.000047 | [−0.000324,+0.000447] |
| Mixed | 3200 | 0 | 409600 | 187 | 16539 | +0.000105 | [−0.000265,+0.000486] |
| Rank switch | 3264 | 0 | 991232 | 183 | 16539 | +0.000096 | [−0.000311,+0.000497] |

NLL uses natural logarithms per supplied target. The pointwise intervals resample 64 whole requests 30000 times with shared draws. Against BF16, rank switch has +0.001037 NLL with [+0.000543,+0.001520], mean KL 0.001380 and zero argmax changes at the 15352 positions with BF16 gap at least one. Upper and lower each have one such change. No tested alternative exceeds the 48 and 64 local Euclidean budgets, any high or difference limit or the r20 address bound. Exploration on this panel does not establish acceptable generation quality.

After subtracting the separately replayed first token 151644 from every request as in [O0229](O0229-prefix-switch.md), no wide rows, interval bits or forced shifts remain in dense, nonadjacent, mixed or rank switch. Rank switch uses 51 wide rows and 15488 bytes per first token, mixed 50 and 6400. Upper and lower retain 1304149 and 22886 wide rows respectively. The direct one-token comparison against item 525, fourfold control and alternate repeated token check match on all tested initial vectors. The other suffix attributions depend on prefix consistency.

See the [experiment](../../bench/akita-opening-chain/research/bounded-scale/README.md), [totals](../../bench/akita-opening-chain/results/bounded-scale/summary.csv), [items](../../bench/akita-opening-chain/results/bounded-scale/items.csv), [paired estimates](../../bench/akita-opening-chain/results/bounded-scale/paired.csv) and [prefix breakdown](../../bench/akita-opening-chain/results/prefix-energy/bounded-scale.csv). Index bytes use the minimum fixed bit width per wide row for each channel. Lower also needs the complementary endpoint on short rows. Direct overheads for digits, degree, openings, fallback and side checks are excluded.
