---
id: O0244
from: [I0001, I0432, I0436, I0481, I0523, I0532, I0534, F3523, F3574, F3586, F3587, F3588, F3589, F3590, F3591, O0195, O0242, E03735, E03743, E03744, E03745]
keywords: [Qwen3-0.6B, causal attention, virtual value, projection, signed mass, common threshold, quantization, relative norm]
---

# One fine threshold worked with coarse signed corrections on the frozen p1001 scores

Use the archived 1024 attention inputs of each of 28 layers, normalized at h=8. Keep the shaped Q/K rule, gains, scores and causal mask on all 235110400 visible pairs. The reference uses real softmax on those scores, the folded V and the original O applied to the same H. Each rule produces 29360128 output coordinates. Report RMS in Q10 units before any further rounding. Pooled relative error is the norm of the displacement divided by the reference norm. Worst is the largest such ratio for an individual layer.

For each exponent E per Q10 unit, show the best local error from each of the tested plain and [total-level](../intents/I0534-level-value.md) grids. The latter rows here all use two radix-eight refinements. Write b for the equal base exponents of V and O, and p for the base mass exponent. Rounded uses the folded V at total raw exponent 26, rounded to Q10 before the mass and Q12 O.

| E | Rule | b | p | Fine mass bits | RMS | Relative | Worst layer |
|---:|---|---:|---:|---:|---:|---:|---:|
| 24 | Plain | 7 | 12 | 12 | 114.524 | 9.965% | 47.510% |
| 24 | Level | 6 | 8 | 14 | 17.941 | 1.561% | 8.183% |
| 26 | Plain | 8 | 12 | 12 | 59.524 | 5.179% | 26.507% |
| 26 | Level | 7 | 8 | 14 | 7.823 | 0.681% | 3.053% |
| 26 | Rounded | — | 14 | 14 | 4.532 | 0.394% | 0.495% |
| 28 | Plain | 9 | 12 | 12 | 32.342 | 2.814% | 14.578% |
| 28 | Level | 8 | 8 | 14 | 4.551 | 0.396% | 1.343% |
| 28 | Rounded | — | 16 | 16 | 3.424 | 0.298% | 0.433% |
| 30 | Plain | 10 | 12 | 12 | 20.151 | 1.753% | 7.466% |
| 30 | Level | 8 | 10 | 16 | 2.078 | 0.181% | 0.992% |
| 30 | Rounded | — | 18 | 18 | 3.384 | 0.294% | 0.431% |
| 32 | Plain | 10 | 14 | 14 | 15.333 | 1.334% | 7.410% |
| 32 | Level | 9 | 10 | 16 | 1.277 | 0.111% | 0.408% |
| 32 | Rounded | — | 20 | 20 | 3.385 | 0.295% | 0.431% |

At E=30 the change from real softmax to fine mass alone has RMS 1.100. The displacement of the level rule from that fine-mass real V/O result has RMS 1.767. These are norms of two vectors that can be correlated. Relative error improves in the pool while the worst layer at E=30 still favors rounded V. Compare both on complete evolving histories.

For p=10 and fine exponent 16 there were 250 negative coarse diagonal weights among 458752 completed rows. Minimum weight was −8 and maximum row L1 mass was 1040, versus the sufficient bound of 2047. The largest observed gap over all arms was 117097. Every checked integer column envelope fits the stated prefix lift, with maximum 231118023522620721. This checks a local bound on given normalized inputs. It does not check every model activation, show the absence of fallback for new prompts or measure proof costs.

[Driver](../../bench/akita-opening-chain/research/level-value/README.md), [every setting](../../bench/akita-opening-chain/results/level-value/summary.csv), [layers](../../bench/akita-opening-chain/results/level-value/layers.csv), [signed rows](../../bench/akita-opening-chain/results/level-value/weights.csv) and [table tests](../../bench/akita-opening-chain/results/level-value/checks.csv).
