---
id: I0072
from: [I0010, I0013, I0038, I0052, I0063, I0071, F0047, F0053, F0077, F0119, F0120]
keywords: [packed accumulation, Fold responses, negacyclic shifts, integer packing, Qwen3]
---

# Can two adjacent short responses share one machine word throughout Fold addition?

Place the [2 coefficients of I0071](I0071-pair-grid.md) at 2i and 2i+1 in a ring of degree D = 1,024. The Akita challenge here contains 31 signed monomials in U = X⁸. Multiplying by Uˢ sends the pair to 2((i+4s) mod 512) and the following position. The sign reversals from X¹⁰²⁴ = −1 always agree. Odd challenge shifts cannot guarantee this property.

## Injectivity on restricted sums

Assume at most 256 blocks and coefficients of absolute value at most 2. Each output receives at most 256 × 31 terms. Even for partial sums in arbitrary order, both coordinates have absolute value at most 15,872.

```
pack(x,y) = x + 32768 y
y = floor((pack + 16384) / 32768)
x = pack − 32768 y
```

In [Lean](../Akita/PairAcc.lean) we proved that decoding is correct for every partial sum and the stored value has absolute value at most 520,109,568. This map, which cannot distinguish (0,1) from (32768,0) over the integers, is injective on this set. Just 16 constants suffice for the packed input values. Replace 2 additions of 32-bit integers with 1 and separate the coefficients at the end. Compared with two independent 32-bit response arrays, this halves that part of the workspace. Storage matches an implementation already using 16 bits. It saves no additions over the original single one-hot addition.

With the same signs we can also obtain the response for d−8 from 2zₓ+3zᵧ. Set this centered term to 0 for padding. Products with uniform ring elements in the inner commitment cannot rely on small coefficients. Committing directly to packed values changes the shortness conditions. Use packing only while computing responses and keep binding each original coefficient. We preserve both responses without requiring recovery of all pre-Fold blocks.

## Response digit count

Four radix-8 digits ranging from −4 to 3 represent [−2340,1755]. Fix positions, take independent uniform sign bits, and bound the sum of squared weights per output by 256 × 31 × 4, since each shift uses exactly one input coefficient for each output. For at most 2²⁴ outputs, the probability that at least 1 coefficient leaves this interval satisfies the bound below. Different outputs can share the same sign sequence.

```
2²⁴ × 2 exp(−1756² / (2 × 256 × 31 × 4)) ≤ 2⁻⁴⁴
```

This is a rejection rate for 1 trial with valid inputs. It cannot establish norm constraints for arbitrary provers or a false acceptance bound.

## Qwen3 and comparison inputs

The [28 integer computations](../../bench/akita-opening-chain/results/qwen3-pair-fold.csv) used the 2²⁶ digits and challenges of [I0066](I0066-merged.md). Order inputs by block, position, then the 512 pairs within a ring. q14_repeated tests dimensions by concatenating the same sequence 4 times. Synthetic inputs used the high 4 bits or the single highest bit of the same 64-bit sequence as [I0062](I0062-selector-orbit.md), multiplying the latter by 15. For all-zero input we used 1 representative position.

| Input | Positions | Draws | Coefficients exceeding 3 digits | Coefficients exceeding 4 digits |
|---|---:|---:|---:|---:|
| q14_pair | 512 | 8 | 78,939 | 0 |
| q14_repeated | 2,048 | 2 | 79,044 | 0 |
| uniform | 512 | 2 | 20,582 | 0 |
| worst_pair | 512 | 8 | 323,939 | 0 |
| fixed | 1 | 8 | 640 | 0 |

We decoded the integer holding both coordinate sums for each output and checked 77,824 pairs at positions indexed by multiples of 127 or the last position using dense negacyclic multiplication from the output side. We simultaneously checked the centered numeric value by a separate product of 512 coefficients. All agreed. peak_word denotes the largest absolute final packed value, peak_one the largest absolute value of 2zₓ+3zᵧ, and coordinate_sumsq the sum of squares of both decoded coordinates. We did not compare timings.
