---
id: O0246
from: [I0001, I0392, I0417, I0482, I0510, I0512, I0514, I0527, I0537, F3447, F3448, F3452, F3605, F3606, F3607, F3608, F3609, F3610, F3611, O0225, E03764, E03767, E03768]
keywords: [Gated DeltaNet, dense direction, integer recurrence, independent rounding, small gate, long context, synthetic head, fixed dictionary]
---

# Exact feedback survived dense directions while small keys exposed two different errors

For [the translated cover](../intents/I0537-feedback-cover.md), sort all 512 starts at each of 256 positive divisor indices. Every union has the intended endpoints and no gaps. An additional 645148 boundary probes passed. Just one index fits the direct unscaled 511-step formula. The 36 successful cases in [the earlier search](O0225-packed-feedback.md) allowed a separate scale.

## Independent decisions

Run 336 artificial head trajectories with 4096 positions and 128 output channels on four [clock increments](../../bench/akita-opening-chain/results/prime-innovation/integer.csv), including slow and reset regimes. The integer key and query have 128 coordinates each. Across the 256 trajectories using the original divisor family, all 134217728 pairs reconstructed the intended remainders and matched signed nearest rounding. There were 2581389 innovation ties, 239793 query ties and 34909244 query remainders indivisible by 128. The old shortcut relying on exact divisibility would miss these inputs. The highest absolute U and Y observed were 257792 and 268512 respectively.

For the other 80 trajectories round at the earlier modified stride. Re-evaluate the unmodified innovation decision on the same numerator, holding even the prefix state at that of the modified trajectory. The answers differed at 8317901 of 41943040 sites. This statistic isolates one step and differs from counting disagreements between two entire trajectories. The 96 original coordinate controls matched the earlier magnitudes, high query counts and query root mean square errors.

## Direction and resolution

At a gate j/256 choose h=j·2ᵏ, g=j·4ᵏ≤256. Approximate a unit direction at radius h. With ρ²=64/g, the ideal multiplier (ρh/128)² stays at j/256. The actual vector can miss the direction, particularly for a small radius. A larger k also makes each integer innovation less precise in the represented state. Here are query errors in the original value units at gain 16, pooled equally over all four clocks. The reference uses continuous directions and the same expiration and clock.

| Input | Reference RMS | k=0 | First radius ≥16 if possible | Largest k |
|---|---:|---:|---:|---:|
| Dense aligned, gates 1 through 16 | 155.38 | 43.7446 | 20.1932 | 10.5305 |
| Dense independent, all gates | 849.85 | 33.6833 | 33.2759 | 31.6791 |
| Dense aligned, all gates | 1447.98 | 28.6172 | 28.2997 | 27.3271 |
| Repeated unit values, coordinate | 0.47903 | 0.015796 | 0.233362 | 0.233362 |
| Repeated unit values, dense | 0.47903 | 0.479029 | 0.233362 | 0.233362 |

The two repeated cases share j=1. The coordinate case already had an exact direction at k=0. On the dense case k=0 rounded the key to zero at every position. A choice based only on j cannot adapt to both geometries at once.

See the [method](../../bench/akita-opening-chain/research/feedback-cover/README.md), [coverage](../../bench/akita-opening-chain/results/feedback-cover/gates.csv), [individual cases](../../bench/akita-opening-chain/results/feedback-cover/cases.csv) and [pooled data](../../bench/akita-opening-chain/results/feedback-cover/summary.csv). No trained weights or actual inference responses enter this test. It gives no estimate of language quality, total cost, or the effect of changing the clock cutoff.
