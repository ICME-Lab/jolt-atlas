---
id: O0260
from: [I0001, I0432, I0435, I0523, I0546, I0552, I0553, I0558, I0559, F3721, F3722, F3764, F3765, F3768, F3769, O0248, O0255, O0258, E03926, E03938, E03939]
keywords: [Qwen3-0.6B, short prefix, prime ladder, signed byte, discrete direction, attention mass, task quality, fixed histories]
---

# Low mass and a short direction together worsened the conditional fit

Use [all 64 histories](../../bench/akita-opening-chain/results/answer-proof/fixed.csv) with 22,956 inputs and 17,375 targets. Compare the original BF16 checkpoint and [once24](O0248-level-history.md) to [the five E=22 procedures](../intents/I0558-grid-prefix.md). Propagate each procedure from the initial embedding through the final gain. The same exponent h=8 applies to the final direction and Q10 scores use shift 18. small61 uses radius 7776 and adjusted input and output gains. Every other short grid uses radius 8192. V is rounded, O is Q12, attention mass is 1024. The short grids change multiple parts at once.

| Procedure | KL from BF16 | Target NLL | Changed top choices | Strong changes | Top hits |
|---|---:|---:|---:|---:|---:|
| BF16 | 0 | 0.155036 | 0 | 0 | 16517 |
| once24 | 0.001324 | 0.155630 | 166 | 0 | 16534 |
| split61 | 0.001639 | 0.157405 | 198 | 1 | 16536 |
| small61 | 0.001612 | 0.157306 | 166 | 1 | 16525 |
| trim61 | 0.001665 | 0.157512 | 186 | 1 | 16525 |
| base61 | 0.001795 | 0.157216 | 191 | 1 | 16519 |
| split64 | 0.001575 | 0.157274 | 175 | 1 | 16520 |

In [the paired comparisons](../../bench/akita-opening-chain/results/grid-prefix/paired.csv), every 95% interval against once24 lies above zero for both KL and NLL. split61 minus base61 reduces KL by 0.00015534 [0.00008132,0.00022870]. Its NLL difference spans zero. So does the KL difference of trim61 minus split61. All strong changes among the 15,352 positions with BF16 gap ≥1 occur in request 675. The table scores a supplied token against the top choice. It gives no sampler replay, task quality margin or speed measurement.

## Scope of the lift checks

Each grid covers 1,308,492 direction rows. All counted 3,264 wide rows, exactly 51 per request. All rows passed the registered energy budget. For split61, small61, trim61 and base61 the largest tested bound on the short product was 9,848,780,366,646,661,047, below 2⁶⁴−59. split64 disables that test. None of these calculations supplies a bound on an actual extracted multiplier. They use the observed divisors. A verifier needs the integer tests, including failures on maliciously chosen inputs.

For split61, trim61 and base61 exactly 50 coordinates per request needed a signed byte adjustment under nearest division by 61. The public row shift sufficed throughout. small61 needed none. The maximum shifted attention address across all grids was 103076 below 131072. No fallback row occurred. The [registered caps](../../bench/akita-opening-chain/results/grid-prefix/caps.csv) agree with [the frozen split61 caps](O0255-factor-direction.md) for the corresponding arm after adjusting the attention update units. The unadjusted embeddings are supplied values. They use a direct bound. The other nonlinear handoffs still require proofs.

See [driver and checks](../../bench/akita-opening-chain/research/grid-prefix/README.md), [model digests](../../bench/akita-opening-chain/results/grid-prefix/registration.csv), [activation digests](../../bench/akita-opening-chain/results/grid-prefix/tables.csv), [requests](../../bench/akita-opening-chain/results/grid-prefix/items.csv) and [totals](../../bench/akita-opening-chain/results/grid-prefix/summary.csv).
