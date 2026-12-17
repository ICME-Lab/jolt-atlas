---
id: O0257
from: [I0392, I0446, I0512, I0554, I0555, I0556, F3742, F3743, F3746, F3748, F3749, F3752, F3753, O0256, E03910, E03914]
keywords: [Gated DeltaNet, raw query, geometric decay, energy lift, moment, expiration, synthetic trajectory, Akita]
---

# A whole-head statistic and clock cutoffs cover every nonzero synthetic read

Repeated all 384 new arms of [O0256](O0256-prime-clock.md) at 4096 rows each, matching every U and Y digest. The test uses the same lower bound d on the prospective normalization divisor. Count a miss if an independent upper on ‖l‖ exceeds (2³²−7)d. This is a sufficient condition for the energy lift of the nearest quotient, not a check that the divisor was selected correctly. The 1,572,864 rows include 182,916 with exactly zero l.

| Available bound | Misses | Misses with l≠0 |
|---|---:|---:|
| Absolute global allowance | 448638 | 265722 |
| Uniform drive budget and full horizon | 397824 | 214908 |
| One V moment | 3600 | 908 |
| One U moment with the live coefficients | 1614 | 188 |
| Better of the two moments | 1594 | 168 |
| Sum of radii of the actual live U rows | 64 | 0 |
| V moment and deterministic clock cutoffs | ≤2692 | 0 |

The [summary](../../bench/akita-opening-chain/results/live-moment/total.csv) and [trajectory results](../../bench/akita-opening-chain/results/live-moment/moments.csv) also include V prefix variants. For the U test use

    128 · ceil(√(ΣU² · Σ_live hᵢ² 2^(2(9+eᵢ−eₜ)))).

The highest U moment observed was 4834389383476014080. All controls use the gate table radius h, even when the realized key is shorter. The V statistic uses the [drive inequality](../intents/I0555-live-moment.md) with the full trajectory. Splitting V by time leaves 522 nonzero misses even with exact prefixes.

## Why whole-head statistics can suffice here

All 908 nonzero V failures were on two clocks. On the unit clock e advances at least once a step. The [discounted integer budget](../intents/I0556-weighted-band.md) has A≤2·511². On the jump clock s=257 and e advances by 16, giving A≤66051. The deterministic cutoffs at gains 1 and 16 are 512 and 8177 on unit, 182 and 2908 on jump. Every applicable [nonzero exception](../../bench/akita-opening-chain/results/live-moment/exceptions.csv) meets the respective cutoff, even at the smallest observed d in each set. This last result is an upper count using the already recorded screens.

In [the optional policy](../../bench/akita-opening-chain/results/live-moment/bounds.csv) a uniform state allowance or the known minimum d meeting a clock cutoff already suffices on many heads. Charge one scalar on a head when needed to cover a nonzero row or to reduce the zero count. This takes 112 moments across the 384 heads. With public clocks and divisors and a public head bit per trajectory this would take 944 bytes of uncompressed moment data and flags in total. An uncovered row could require a direct l=0 test within the field projection. On arbitrary data a further fallback for small nonzero l is needed. For example, reveal each signed coordinate and verify the projection before using its magnitude.

The gate and clock data, public divisors, reduction for the selected moments, genuine U proof, zero and fallback tests and their binding to each position still have a cost. None of these figures is an Akita time or packet measurement. No actual model traces were used. See the [reproduction notes](../../bench/akita-opening-chain/research/live-moment/README.md).
