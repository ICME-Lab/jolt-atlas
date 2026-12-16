---
id: O0245
from: [I0001, I0053, I0111, I0171, I0527, I0532, I0533, I0534, I0535, F3592, F3593, F3594, F3595, F3596, F3597, O0240, O0242, O0244, E03749, E03750, E03751, E03757]
keywords: [Akita, model digits, Qwen3-0.6B, sparse exceptions, activation, grouped opening, schedule size, signed source]
---

# Four short slots reduced scheduled output size while increasing the number of input digits

Consider just Up, Down, V and O, comprising 84, 84, 28 and 56 physical blocks of 1024² entries. Fold the BF16 input gains into the two input-side matrices. At the seven combinations selected for the propagated comparison, split each rounded integer at the desired finest scale into a base and two signed radix-eight digits. Recompose and check every one of the 264241152 entries per combination. Use the [square](../intents/I0535-level-model.md) or a wider column with the same effective base width. None of the numbers below includes a claim about a complete inference proof.

## Sparse correction counts

Count one carry above a centered base, regardless of its nonzero value. The last column counts exceptions for a different single 16-bit storage of the finest value. This last format cannot supply the desired mixed read on its own. Equal matrix grids at E=26 and 28 share one row.

| E | Up/Down exponent | V/O exponent | Base 6 | Base 8 | Base 10 | Base 12 | Base 16 | Fine 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 8 | 6 | 3859803 | 29889 | 675 | 16 | 0 | 675 |
| 26 | 9 | 6 | 16971184 | 195900 | 2021 | 66 | 3 | 2023 |
| 26,28 | 9 | 7 | 18751440 | 306751 | 2872 | 66 | 3 | 2872 |
| 28 | 9 | 8 | 21822605 | 909863 | 23800 | 67 | 3 | 23760 |
| 30 | 10 | 8 | 58368673 | 3853702 | 29848 | 675 | 5 | 29810 |
| 32 | 11 | 9 | 110098409 | 18749019 | 306588 | 2876 | 6 | 306255 |

At E=30 the base reaches magnitude 74880. Of 29848 exceptions at 10 bits, 8039 are on Up, 29 on Down, 21780 on V and none on O. Nonzero counts for the two refinements are 86.26% and 65.88% of all entries, and 57.61% have both present. A sparse scheme for the two low planes themselves looks unpromising on these grids.

The best independent output and input shifts at 10 bits leave 24322 and 27603 exceptions respectively. Charging six bytes per position and carry plus four per shifted channel of any chosen tensor, selecting among the two shifted versions and the original per tensor gives 169010 bytes versus 179088 for the original. This excludes the format, mode map, authentication and reader time. At 12 bits the unshifted count costs 4050 bytes. Keep both direct bases for testing.

## Same 22 matrix axes

Use the signed source planner on 63 polynomials with four physical blocks each before adding the digit slots. The separate-column layouts keep the same 22 variables and add columns. The square keeps 63 polynomials and takes 24 variables. The split layout commits 63 two-face tables at 23 variables and 63 bases at 22. A two-face signed 3-bit version still needs a total endpoint rule at z=−1. The single-value control does not implement the level read. All listed choices have one inner source digit per stored value.

| Shape | Inner inputs | Root outputs | All outputs | Setup fields | Est. proof B |
|---|---:|---:|---:|---:|---:|
| Single 16 | 264241152 | 22328704 | 27516672 | 2838528 | 79226 |
| Three 8 | 792723456 | 25468672 | 31694208 | 4257792 | 79343 |
| Three 10 | 792723456 | 29689216 | 35572224 | 6386688 | 79344 |
| Split 10+3 | 792723456 | 34805760 | 41592704 | 3145728 | 79459 |
| Square 4 | 1056964608 | 23395968 | 28682496 | 2097152 | 79227 |
| Square 5 | 1056964608 | 24774016 | 30181120 | 2838528 | 79227 |

Square 5 at a 10-bit base saves 15.16% of scheduled outputs relative to three 10-bit columns, but uses one third more input digits. Its challenge profile has 31 unit shifts. Matrix orientation, earlier arithmetic, correction evaluation, two line coefficients, claims and the cost of the extra input digits can change the comparison. The [51 plans](../../bench/akita-opening-chain/results/level-model/prices.csv) all passed catalog reload. These are estimates, with no throughput or binding inference from the planner. [Source profiles](../../bench/akita-opening-chain/results/level-model/profiles.csv), [exception totals](../../bench/akita-opening-chain/results/level-model/exceptions.csv), [per tensor](../../bench/akita-opening-chain/results/level-model/blocks.csv), [methods](../../bench/akita-opening-chain/research/level-model/README.md).
