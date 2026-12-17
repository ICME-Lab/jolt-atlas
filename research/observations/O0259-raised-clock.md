---
id: O0259
from: [I0114, I0392, I0432, I0472, I0473, I0475, I0527, I0551, I0554, I0555, I0557, F3755, F3756, F3757, F3758, F3759, F3760, F3761, F3762, F3763, O0132, O0254, O0256, E03913, E03917, E03918, E03919, E03924]
keywords: [Akita, recurrent layer, direct root, stationary axis, signed source, product cap, Gated DeltaNet, gain, prime ladder]
---

# One extra stationary bit leaves room for both code digits

Use a 32-head, 128-value-channel layer at T=1024 or 4096. There are 64 logical code columns with two digits each and 64 upper indices. The lower remainders, range arguments and the rest of the model are outside these plans. Use the pinned planner at opening basis three and audit each root. The figures sum the root and recursive output witness lengths. Compare [narrow schedules](../../bench/akita-opening-chain/results/prime-clock/prices.csv) with [wide schedules](../../bench/akita-opening-chain/results/raised-clock/prices.csv).

| Layout | T=1024 | T=4096 |
|---|---:|---:|
| One signed 16-bit group, width 192 | 14368000 | 20670976 |
| Separate byte upper and width-128 codes | 16365696 | 22472064 |
| Separate byte upper and raised width-64 codes | 13154176 | 20217984 |
| Nine-bit upper and raised 12-, 13- or 16-bit codes | 13475456 | 20217984 |

For the [narrow case](../intents/I0554-prime-clock.md), the [actual orbits and caps](../../bench/akita-opening-chain/results/prime-clock/room.csv) make the raised group the only passing coupled plan among the first three with radix 6400. All raised groups permit one 128-channel head per carrier with at least two stationary positions. The one-group upper would also exceed the crossed product room. The separate width-128 code test on its own gives a 256-wide carrier at T=4096.

## Wider table and gain

For the [wider case](../intents/I0557-raised-clock.md) the nine-bit group passes the crossed test with independent multipliers for both upper indices. The [measured code profiles](../../bench/akita-opening-chain/results/raised-clock/profiles.csv) at both heights use mass 62, carrier 128 and one chunk. At both 12 and 13 bits there are two radix-128 source digits and product bound 33816447. At 16 bits the radix is 512 and the bound 134479359. The [arithmetic screen](../../bench/akita-opening-chain/results/raised-clock/room.csv) at p≤2²⁵ gives 4666521422460354560 for U with 13 bits at gain 16 and radix 4096. The corresponding 16-bit test exceeds the field. The tighter prime ceiling and F3763 supply another sufficient case for the latter. The full original prime limit uses the same argument with the smaller product bound. These are conditional arithmetic checks with a presumed common short product on the two stationary slots. No empirical extraction test or complete implementation of these layouts is claimed.

Retuning only [six gate entries](../../bench/akita-opening-chain/results/raised-clock/retuned.csv) to enforce p≤33420000 and changing the gain give the following synthetic controls. Across all four clocks aggregate RMS with equal weights. The ordinary error compares qY/(gM) with the real replay. The final columns compare directions after stabilization at 0.016384. All 32 control digests for the original gain-16 arm matched [O0256](O0256-prime-clock.md).

| Pattern | Original 16 | Retuned 16 | Retuned 8 | Direction at retuned 16 | Direction at retuned 8 |
|---|---:|---:|---:|---:|---:|
| Independent | 29.029 | 29.058 | 29.058 | 0.11153 | 0.11161 |
| Aligned | 25.781 | 25.802 | 25.802 | 0.018206 | 0.018206 |
| Low gates | 9.0794 | 9.0794 | 9.0795 | 0.037894 | 0.037895 |
| Weak repeated key | 0.21862 | 0.21862 | 0.44581 | 0.32696 | 0.32706 |

The output counts give no reason to change either the gain or the original wide primes if the 13-bit schedule is available. Source decoding cost can still differ. The synthetic comparison says nothing directly about quality on actual model histories. See [all 128 cases](../../bench/akita-opening-chain/results/raised-clock/cases.csv), [paired averages](../../bench/akita-opening-chain/results/raised-clock/summary.csv) and [reproduction](../../bench/akita-opening-chain/research/raised-clock/README.md).
