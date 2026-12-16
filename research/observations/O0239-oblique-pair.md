---
id: O0239
from: [I0412, I0432, I0435, I0474, I0476, I0478, I0523, I0526, I0527, I0528, F3258, F3550, F3551, F3552, F3553, F3554, F3555, F3556, O0190, O0235, E03703, E03708, E03709, E03713, E03719, E03720]
keywords: [Qwen3-0.6B, rotary embedding, raw QK, odd determinant, coefficient rounding, gain folding, weight exponent, normalized scores, total variation]
---

# Coefficient precision dominated the small change in paired rounding

On the archived p1001 integer states, recompute H in the [folded units](../intents/I0523-folded-prefix.md). Use all 28 layers, 1024 input positions, 88080384 Q/K coordinates and 235110400 causal logits per procedure. Each new calculation receives the original input of its own layer. The common reference uses the unrounded normalized input and folded BF16 weights, with the g26 gain and Q8 phase integers, then softmax. The measured rows use r20. Score RMS is after temperature scaling. TV is the mean total variation distance per causal probability row.

The shaped control rounds v26 to Q10 before the old integer root and rotation. Raw procedures cap their registered exponent v at 26 or 22. For both hidden exponents only 149 of 672 heads admitted v26 under the four-step Gram bound. Another 122,113,102,104,82 used 25,24,23,22,21 respectively. The lower ceiling uses v22 on 590 heads and v21 on 82.

| h | Method | Coordinate RMS | Score RMS | Mean TV | Worst TV | Max address |
|---:|---|---:|---:|---:|---:|---:|
| 10 | Shaped control | 0.2890 | 0.06276 | 0.01318 | 0.08494 | 117016 |
| 10 | Nearest 26 | 0.2888 | 0.06276 | 0.01317 | 0.08456 | 116999 |
| 10 | Fixed 26 | 7.1565 | 1.95333 | 0.31799 | 0.99838 | 133870 |
| 10 | Dynamic 26 | 1.0194 | 0.36321 | 0.05823 | 0.74093 | 116855 |
| 10 | Dense 26 | 0.8098 | 0.30471 | 0.05597 | 0.63371 | 116612 |
| 10 | Dense 22 | 0.4993 | 0.14305 | 0.02473 | 0.39476 | 116773 |
| 8 | Shaped control | 0.2898 | 0.06289 | 0.01327 | 0.08667 | 117097 |
| 8 | Nearest 22 | 0.2907 | 0.06302 | 0.01326 | 0.08662 | 117093 |
| 8 | Dynamic 22 | 0.5790 | 0.17218 | 0.02503 | 0.37271 | 116820 |
| 8 | Dense 22 | 0.4893 | 0.14217 | 0.02445 | 0.37790 | 116823 |
| 8 | NAF 22 | 0.6479 | 0.20227 | 0.03662 | 0.63792 | 116906 |

Fixed and dynamic use the 24-bit prime table with two byte highs. The [grid](../../bench/akita-opening-chain/results/oblique-pair/cells.csv) has 989 primes and 18190 intervals of minimum width 67128. Fixed 26 at both h values had one row outside the 17-bit address range. All rows remain in the table of results, with the numerical weight set to zero beyond the table. Such a row is ineligible under the original test. Do not infer admission from the diagnostic error alone.

Dense and NAF use [the coupled rule](../intents/I0528-oblique-pair.md). In dense 22 at h=8, only 44164 scalar outputs differed from independent nearest on the same transformed inputs. This number isolates the extra signed correction in the coupled decision. The error from the coefficient grid itself was much larger. Against the rotation on the same raw integer W and H, the local RMS including the final rounding was 0.4880. The weight change alone gave RMS 0.0267 at h=8 and 0.1053 at h=10. The 60 heads with the largest h=8 weight perturbations contributed 77.32 percent of their squared total, led by layer 1. The largest local errors were late key heads. Test registration by head as proposed in E03720 before any propagated comparison.

See the [calculation and references](../../bench/akita-opening-chain/research/oblique-pair/README.md), [full summary](../../bench/akita-opening-chain/results/oblique-pair/summary.csv), [head checks](../../bench/akita-opening-chain/results/oblique-pair/heads.csv), [coordinate errors](../../bench/akita-opening-chain/results/oblique-pair/coordinates.csv) and [row aggregates](../../bench/akita-opening-chain/results/oblique-pair/scores.csv). Address coverage, numerical errors and scalar membership counts alone establish neither prediction quality nor the cost of forming and authenticating the coefficients.
