---
id: O0203
from: [I0146, I0147, I0161, I0460, I0462, I0491, F3335, F3337, O0005, O0182, E03488, E03491, E03492, E03493]
keywords: [Qwen3, short rectangle, sparse binary projection, convolution, loose bound, residual stream, normalization]
---

# Unequal sparse filter lengths admit short coefficients on most Q10 planes

Use the [ten Q10 traces](../../bench/akita-opening-chain/research/guarded-norm/README.md) and verify all 570 stage maxima and high counts before projecting. For each matrix of signed low X or Y words, use independent signs by row and column, then one reproducible filter pair per dimension per setting. The inputs include 57 states per request and both families at each state. Require every honest response coefficient to lie in [−31473663,31473663]. The [range implication](../intents/I0491-short-rectangle.md) allows a combined magnitude below 2²⁷ after restoring public corrections up to 127·65536.

| lengths | fixed weights | accepted planes / 1140 | accepted live sites | additions per attempted site |
| --- | --- | ---: | ---: | ---: |
| 258 × 129 | full binary alphabet | 504 | 38.03% | 80.74 |
| 512 × 384 | 59,25 | 962 | 81.44% | 47.13 |
| 2048 × 384 | 37,25 | 1137 | 99.68% | 38.88 |
| 4096 × 258 | 31,30 | 1140 | 100.00% | 37.81 |

The [first sparse setting](../../bench/akita-opening-chain/results/short-rectangle/summary.csv) still needs direct fallback on 178 planes. In the third row only three planes need it. The last row has maximum absolute coefficient 24814069. On p1001 at 1024 positions the third row covers all 119537664 sites. The direct construction uses 4647026688 integer additions, and a public four-byte coefficient list would cost 1108536 bytes. The last row there needs 4519784448 additions and 1984968 bytes. For scale the [old full packet](O0072-direct-bins.md) at target 120 was 305381 bytes apart from its external inputs.

The [plane records](../../bench/akita-opening-chain/results/short-rectangle/coefficients.csv) cover every attempt, including failures. One sample per matrix and setting cannot bound future fallback rates. The [calculation](../../bench/akita-opening-chain/research/short-rectangle/README.md) checks one evaluation per polynomial against an independent matrix read over the Akita prime. This is a coefficient and operation count study with reproducible pseudorandom choices. It measures neither transcript security, subgroup opening cost, runtime nor the downstream conditions on the state.
