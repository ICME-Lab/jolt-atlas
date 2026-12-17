---
id: O0263
from: [I0001, I0432, I0435, I0498, I0558, I0559, I0561, F3795, F3796, F3797, F3798, F3799, F3800, F3801, O0248, O0258, O0260, O0262, E03939, E03940, E03942, E03953, E03955, E03956, E03957]
keywords: [attention precision, exact mass, prime ladder, integer inference, causal prefix, fixed histories, Qwen3-0.6B, shifted exponential]
---

# Raising the attention mass within the same direction scale restored most of the conditional fit

Use all 64 [original histories](O0248-level-history.md), 22,956 inputs and 17,375 supplied targets. Keep the [four odd grids](O0260-grid-prefix.md) and change attention mass to 2ᵖ for p=12. Include p=11 on small61. Use [the same integer input units](../intents/I0561-mass-isolation.md) at every direction, including the embedding adjustment. At p=10 the [two replay controls](../../bench/akita-opening-chain/results/mass-isolation/audit.csv) for each of five grids reproduced every recorded statistic and digest on requests 681 and 675. The [single-token comparison](../../bench/akita-opening-chain/results/mass-isolation/first.csv) accounts for every wide row and unshifted signed-byte overflow in the p=10 panel.

| Rule | KL from BF16 | NLL | Change in NLL from p=10 | Changed top | Strong changes | Hits |
|---|---:|---:|---:|---:|---:|---:|
| once24 | 0.001324 | 0.155630 | — | 166 | 0 | 16534 |
| split61p12 | 0.001347 | 0.155994 | −0.001412 | 172 | 0 | 16541 |
| small61p12 | 0.001269 | 0.156276 | −0.001030 | 153 | 0 | 16531 |
| base61p12 | 0.001507 | 0.156057 | −0.001159 | 190 | 0 | 16539 |
| trim61p12 | 0.001316 | 0.155965 | −0.001547 | 174 | 0 | 16539 |
| small61p11 | 0.001333 | 0.156337 | −0.000969 | 171 | 0 | 16549 |

Each paired 95% interval versus the corresponding p=10 trajectory lies below zero for both KL and NLL. All five lost the earlier strong change in request 675. Relative to once24 the trim61p12 intervals span zero for both KL [−0.0000692,+0.0000547] and NLL [−0.000199,+0.000862]. small61p12 has the lowest KL point estimate and zero signed byte adjustments. Its NLL difference against once24 is +0.000647 [+0.000112,+0.001190]. Higher top-hit counts do not imply lower loss. These are repeatedly screened requests, with no reserved quality margin, generation claim or proof timing.

No short-product budget, pre-score energy bound or address check failed. Every procedure counted 3264 wide rows out of 1308492. The [constant audit](../../bench/akita-opening-chain/results/mass-isolation/constants.csv) reproduced the g26 gain digest, maximum gain magnitude 4668 and maximum squared phase radius 65897 on all 4096 positions. Both adjacent columns matched at all 5,583,881 integer addresses covered by the [conditional rescue](../intents/I0561-mass-isolation.md), including the 56 nonzero displacement classes. No displacement was required by the fixed panel. The rare-input cost, authenticated labels and the underlying proof obligations remain.

See [method](../../bench/akita-opening-chain/research/mass-isolation/README.md), [requests](../../bench/akita-opening-chain/results/mass-isolation/items.csv), [totals](../../bench/akita-opening-chain/results/mass-isolation/summary.csv) and [paired comparisons](../../bench/akita-opening-chain/results/mass-isolation/paired.csv).
