---
id: O0251
from: [I0001, I0437, I0440, I0451, I0465, I0540, I0541, I0542, F3643, F3649, F3650, O0170, O0173, O0175, O0214, E03810, E03811, E03812, E03817, E03838]
keywords: [Akita, Qwen3-0.6B, virtual SwiGLU, rational lookup, fraction tree, mixed poles, prime subfield, irreducible cubic, paired timing, FFN]
---

# Mixing two independent probes saved 2.56 percent on the public FFN

Hold the [v16 integer procedure](O0173-swiglu-proof.md) fixed across 28 layers of 64 complete supplied sequences. Cover all 22956 input positions and 17375 response targets. Compare the [implicit suffix](O0175-constant-suffix.md) shared control with three [single fractions](../intents/I0542-probe-round.md) using exactly the same public inputs, outputs, stage plans and table. Both independent poles use a fresh mixture coefficient in the second arm. The third arm restricts the pole sum to the prime field. The fourth samples an irreducible cubic there and two extension coefficients for the numerator. Include challenge construction, projections and Akita openings.

Each of the [256 timed packets](../../bench/akita-opening-chain/results/probe-cost/time.csv) passed its own reader. The shared control reproduced every earlier digest, with equal side data, commitment sizes and range transcript across arms. On a separate [signed fixture](../../bench/akita-opening-chain/results/probe-cost/check.csv) all four readers passed and all [33 changes](../../bench/akita-opening-chain/results/probe-cost/tamper.csv) were rejected. The [14 isolated tests](../../bench/akita-opening-chain/results/probe-cost/tests.log) include the cubic test against separate polynomial arithmetic on 1155 samples. No observed abort or fallback.

## Request means

On an M3 Pro with four Rayon threads, run a separate producer and reader for each arm. Rotate all 24 orders with 16 appearances of each mode in each position. Warm clocks include the calculation. Wall clocks also include process start, setup and I/O. Memory uses decimal GB. See [distributions](../../bench/akita-opening-chain/results/probe-cost/distribution.csv), [paired effects](../../bench/akita-opening-chain/results/probe-cost/effects.csv) and [reproduction](../../bench/akita-opening-chain/research/probe-cost/README.md).

| Metric | Shared | Independent mixture | Constrained mixture | Cubic |
|---|---:|---:|---:|---:|
| Occurrence tree, s | 1.23571 | 1.15803 | 1.15873 | 1.37150 |
| Warm producer, s | 2.87217 | 2.79861 | 2.79696 | 3.02719 |
| Producer wall, s | 3.62918 | 3.55579 | 3.55366 | 3.78433 |
| Producer peak RSS, GB | 1.62529 | 1.60035 | 1.60392 | 1.60170 |
| Warm reader, s | 0.92162 | 0.92331 | 0.92363 | 0.92867 |
| Reader wall, s | 1.67185 | 1.67440 | 1.67450 | 1.68009 |
| Reader peak RSS, GB | 1.19243 | 1.19243 | 1.19243 | 1.19243 |
| Reduction, bytes | 779084 | 779084 | 779084 | 804452 |
| Packet, bytes | 854191 | 854183 | 854190 | 879552 |
| Side data, bytes | 309362 | 309362 | 309362 | 309362 |

Use percentile intervals from 30000 paired request resamples of ratios of means. Independent mixture divided by shared gives tree 0.93714 [0.93387, 0.94074], warm producer 0.97439 [0.97057, 0.97812], producer wall 0.97978 [0.97673, 0.98279], producer RSS 0.98465 [0.98049, 0.98884] and warm reader 1.00184 [1.00034, 1.00386]. The tree was faster on all 64 and the warm proof on 60. The warm ratio was 0.97391 with the mixture first and 0.97482 with it later. Packet differences between quadratic checks are in the final opening. The [quartet comparison](O0214-quartet-proof.md) added 10752 reduction bytes in a separate experiment. Do not combine their timing ratios.

The constrained to independent warm ratio was 0.99941 [0.99493, 1.00396], with 32 of 64 smaller. Cubic divided by shared was 1.05397 [1.04977, 1.05801], slower on all 64. The extra high coefficient cost exactly 16·84·b bytes at depth b on every request. A cheaper initial denominator did not cover the added degree here.

## Scope

For a false fixed histogram, D=N+M−1 for N occurrences and M allowed keys, q=p², and independent uniform draws as prescribed, the conditional upper bounds are D²/q², D²/q²+1/q, D²/p³+1/q and D/(p³−p)+1/q in the order above. See [the quadratic analysis](../intents/I0437-mixed-poles.md), [restricted poles](../intents/I0542-probe-round.md) and [cubic sampler](../intents/I0541-cubic-sampler.md). The mixture changes the error budget. Retain shared when the extra term is unacceptable. Account separately for challenge bias, rejection, reduction, binding, Fiat–Shamir and composition. These are public-stage measurements. They establish neither a full security level nor a total inference speedup, task score or GPU result.
