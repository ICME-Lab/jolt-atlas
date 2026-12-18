---
id: O0357
from: [I0053, I0579, I0650, I0652, I0654, F4470, F4471, F4472, F4473, F4474, F4484, F4485, F4486, F4487, F4488, O0349, O0354, E04662, E04663, E04664, E04666, E04667, E04668]
keywords: [Qwen3-4B-Instruct-2507, Q40, Down, partial sums, Cauchy bound, signed weights, tile, high words, dense row, marked range]
---

# Exact projection guards and a small dense bank for rare high bands

Independently replay the [two new 4B registrations](O0354-head.md) through 36 layers and the last direction on all eight histories. Match every registration and all 288 state digests per arm. Use the [audit](../../bench/akita-opening-chain/research/qwen4b/audit.py) and [signed census](../../bench/akita-opening-chain/research/qwen4b/census.cpp).

## Storage depends on the matrix

Include 15,345 tiles of 512 by 512. There are 4,022,599,680 coefficients, of which 327,680 are padding zeros in the tied matrix.

| Weights outside signed interval | 8 bits | 12 bits | 16 bits |
|---|---:|---:|---:|
| [row](../../bench/akita-opening-chain/results/qwen4b/widths4.csv) | 739,811,774 | 2,453,719 | 54 |
| [head](../../bench/akita-opening-chain/results/qwen4b/headwidths4.csv) | 647,696,579 | 515,318 | 54 |
| head QKV | 287,167,009 | 512,285 | 0 |
| head Gate | 503,086 | 33 | 0 |
| head Up | 102,644,713 | 2,659 | 54 |
| head Down | 141,793,862 | 306 | 0 |

A sparse signed-byte correction has very different support on Gate and QKV. QKV also dominates the remaining twelve-bit exceptions. The counts concern stored coefficients before applying output scales. A sparse proof would incur additional selection and authentication costs.

## Down as one exact integer product

First check the maximum absolute coefficient times the input one-norm. Only for rows at or above 2⁵³ check the dot product of absolute inputs and the 9,728 column maxima over all 2,560 output rows. [F4470–F4474](../Akita/ProjectionGuards.lean) bound disjoint partial sums. The application assumes exact integer inputs and binary64 multiplication and addition with no reduced-precision mode.

| Replay | Rows flagged among 294,912 | Largest simple bound | Largest refined bound among flags |
|---|---:|---:|---:|
| [row](../../bench/akita-opening-chain/results/qwen4b/guards4.csv) | 45 | 14,616,126,420,603,072 | 8,178,234,462,166,178 |
| [head](../../bench/akita-opening-chain/results/qwen4b/headguards4.csv) | 46 | 14,633,993,211,842,928 | 8,178,234,462,166,178 |

Only 16 of 288 layer-history pairs trigger the refinement per arm. Every refined bound is below 2⁵³. A split remains necessary as a fallback. The replay used the preexisting exact split where called for. This is a sufficient condition for using a single product and does not measure the speed of either implementation.

## Few wide rows, dense within each row

Count 73 direction stages per history, 598,016 rows per arm. At 20 bits the [row profile](../../bench/akita-opening-chain/results/qwen4b/upper4.csv) has 870 affected rows with at least 1,196 nonzeros each and at most 136 affected rows per history. The [head profile](../../bench/akita-opening-chain/results/qwen4b/headupper4.csv) has 873, at least 1,208 and at most 135. Each has 464 affected rows at position zero. These nonzeros use the original maximal shift. On head its public residual upper planes average 67,320 bytes per history with extremes 42,560 and 83,520. By comparison, 18 and 22 bits give 3,270,200 and 16,240 bytes on average.

For the [new split](../intents/I0654-upper-bank.md) the row selection is unchanged. One 512 by 1024 plane holds 204 full 2,560-word rows before alignment, with head using at most 345,600 words. On every affected head coordinate check the combined 20-bit upper value, both virtual lower ranges and exact reconstruction. [F4484–F4488](../Akita/UpperBank.lean) also permit noncanonical physical digits where only their linear combination enters the equations. Summing 152064·1024 plus 2560 times twice the number of k=17..20 rows and three times the number of k=21..24 rows in the [head histograms](../../bench/akita-opening-chain/results/qwen4b/headnorm4.csv) gives 283,178,496–296,475,136 marked entries per history. The conditional general cap is 729,808,896. Keep a deterministic assignment from bound band labels, a fallback and distinct budgets for other ranges. These checks neither fix the binding protocol nor price the device reductions.
