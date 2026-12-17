---
id: O0254
from: [I0114, I0475, I0527, I0545, I0548, I0549, I0550, I0551, F3257, F3548, F3698, F3700, F3712, F3713, F3714, F3715, F3716, F3717, O0170, O0240, O0250, O0252, E03867, E03869, E03871, E03883]
keywords: [Akita, balanced decomposition, primary witness length, three planes, common multiplier, stationary bit, independent certificate, transpose, prime radix]
---

# Three six-bit columns pass the prime test with one transpose at height 18

Use the fixed 64 requests with 14, 44 and 6 inputs at height 18, 19 and 20 after channel extension and time padding. Plan one separate group with 28 layers using the [same policy](O0240-weak-pairs.md) and reload every direct coefficient layout. The table averages the planner estimates over those requests.

| Per layer | Root outputs | Total outputs | Setup elements | Payload bytes |
|---|---:|---:|---:|---:|
| Three signed 6-bit | 6087216 | 9233364 | 1788864 | 76254.84 |
| Four signed 6-bit | 7331616 | 11002964 | 2454144 | 78156.88 |
| Three signed 8-bit | 6316592 | 9472716 | 1788864 | 76254.84 |
| One signed 16-bit | 4602128 | 7623736 | 630784 | 75973.63 |

Three six-bit columns have 16.08% fewer root plus recursive outputs and 27.11% fewer setup elements than four. The byte contract at height 18 selects the same decomposition as the six-bit contract. A packed single word requires a way to return the separate components for arithmetic. These are isolated sizes. They do not include the lower ranges, lookup, folded terminal, joint group selection, actual communication or proving time.

## Which keys fit?

At the [prime radix](../intents/I0549-prime-keys.md) 306877 the six-bit discrepancy bounds are 300919, 34751 and 34751. At the last two heights even crossing three independent multipliers passes. At 18 the crossed bound on the entire sum is 108933907924233928452, too large. The [two-plus-one permutation](../intents/I0551-triple-layout.md) brings it to 1756998514906998846 with at least 1024 stationary coordinates per block. For bytes all three heights pass the latter test and miss the former. At height 18 the initial byte bound 306871 is just six below the modulus. Higher response diameters can change this answer. The old independent integer radix test misses all these triples.

With four six-bit columns even the common-multiplier bound at the least admissible uniform integer radix fails at all heights. This leaves other keys and separate tests open. Every successful arithmetic check assumes the actual weak certificates and matching complete words with the specified alignment, including padding. None of the plans proves an inference statement.

See the [procedure](../../bench/akita-opening-chain/research/triple-layout/README.md), [prices](../../bench/akita-opening-chain/results/triple-layout/prices.csv), [profiles](../../bench/akita-opening-chain/results/triple-layout/profiles.csv), [arithmetic](../../bench/akita-opening-chain/results/triple-layout/room.csv) and [averages](../../bench/akita-opening-chain/results/triple-layout/averages.csv).
