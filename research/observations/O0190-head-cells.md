---
id: O0190
from: [I0412, I0418, I0419, I0425, I0435, I0471, I0474, I0475, I0476, F3252, F3258, F3259, F3260, F3261, F3262, F3263, O0165, O0188, O0189, E03375, E03376, E03378, E03379, E03380, E03385]
keywords: [Qwen3-0.6B, raw QK, energy cells, projected attention, common mass, softmax, total variation, fixed histories, signed powers]
---

# One fixed coefficient per position and head came close to adaptive scaling on p1001

[The shared table](../intents/I0476-head-cells.md) uses 777 checked [primes](../../bench/akita-opening-chain/results/head-cells/primes.csv). The nonempty [intervals by band](../../bench/akita-opening-chain/results/head-cells/bands.csv) partition 140738560 through 2⁶⁴−60 into 14,297 cells. The widest contains 87,145,731,620,969,280 integers. The largest relative scale error bound is 0.002618 rounded upward. All upper endpoints pass the integer test of F3260. The [safe scales](../../bench/akita-opening-chain/results/head-cells/schedule.csv) use 543 Q12, 79 Q11 and 50 Q10 heads out of 672. The fixed shifts run from 4 through 10.

Use the 1,024 positions of the Q10 p1001 trace as frozen inputs to each attention block. Recompute Y from the original states with [the mass-five rule](O0188-small-norm.md). Use the g26 gain digest and Q8 trigonometric codes. The local reference multiplies this integer Y by the original BF16 projection matrices without projection or rotation rounding and uses these same discrete gains and phases. Its row probabilities use continuous softmax with τ=64√128·(26/16)². Each candidate uses the [r20 mass rule](../intents/I0435-common-mass.md) with K=1, including the diagonal correction.

| Projection and rounding | Q/K RMS in codes | Score RMS in units of τ | Mean row TV | Peak row TV | Peak address |
|---|---:|---:|---:|---:|---:|
| Q12 shaped control | 0.29440 | 0.06347 | 0.013338 | 0.08341 | 117098 |
| Mixed shaped | 0.30078 | 0.06414 | 0.013457 | 0.08341 | 117098 |
| Mixed nearest to the unrounded target | 0.30049 | 0.06411 | 0.013411 | 0.08215 | 117344 |
| Mixed dense J | 0.30049 | 0.06410 | 0.013406 | 0.08320 | 117358 |
| Mixed fixed | 0.30181 | 0.06460 | 0.013669 | 0.08147 | 117355 |
| Mixed two shifts | 0.30106 | 0.06434 | 0.013611 | 0.08204 | 117376 |
| Mixed dynamic | 0.30083 | 0.06425 | 0.013590 | 0.08198 | 117390 |

All 88,080,384 channels and 235,110,400 causal query-key pairs were included per treatment. TV is half the summed absolute probability difference per row, averaged equally over the 458,752 query rows. There were no shifted addresses outside 17 bits. The 688,128 head rows [used](../../bench/akita-opening-chain/results/head-cells/use.csv) 5,736 distinct cells. The largest absolute cell numerator was 2,894,017,962,912. The two-shift control used the finer shift on 457,894 head rows.

Holding the gains and phases fixed, projection weight quantization alone gave 0.08392 RMS codes at mixed precision before output rounding. At the real projection the joint gain and phase change from the continuous scaled coefficients gave 0.03457 RMS. These errors need not be independent. The shaped control uses the same frozen Y as every other treatment.

See the [summary](../../bench/akita-opening-chain/results/head-cells/summary.csv), [per-head values](../../bench/akita-opening-chain/results/head-cells/coordinates.csv), [scores](../../bench/akita-opening-chain/results/head-cells/scores.csv) and [reproduction steps](../../bench/akita-opening-chain/research/head-cells/README.md). These are local measurements. They do not bound downstream task loss or establish a proof-time ordering.
