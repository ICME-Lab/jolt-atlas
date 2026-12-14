---
id: I0095
from: [I0038, I0069, I0088, I0091, I0092, I0094, F0203, F0206, F0207, F0215, F0228]
keywords: [reflection symmetry, range polynomials, signed digits, gate witness, Fold]
---

# How can we share checks for different ranges stored in the same signed digits?

Of the gate witness’s 19 components, 14 have the usual eight values. Three have two values and one each has four and five values. All stored digits lie in −4…3, but we specify a range 0…n−1 for x obtained by first adding 4. Reflection x↦n−1−x multiplies Rₙ(x)=∏ᵢ(x−i) by (−1)ⁿ.

See the [general algebraic conditions](../Akita/Alphabet.lean). Encode four cells in radix n. Reflecting the entire group amounts to subtracting its code from the maximum. For even widths, add the weights of the two reflected patterns. For the five-value table, subtract them. The central pattern of all 2s stays at 2 after Fold and contributes nothing. The original signed computation must still distinguish each input.

Merge the eight-value components into the weights of the 32 and 2,048 classes used to evaluate the [first two rounds](I0088-word-fold.md). This works across tables sharing the first two coordinates and the evaluation point. The three smaller ranges add 470 representatives in total for pairs and four-cell groups. Subsequent numerical computation looks up the four-cell table twice before first writing eight cells’ worth of data into an extension field vector.

This method reduces work on the newly introduced gate tables. Whether total computation falls below the original method that sent the gate values requires a separate evaluation.

The [implementation](../../bench/akita-opening-chain/research/qwen-fold/mlp.rs) adds only the three narrow tables and merges eight-value checks into the distribution for D. Evaluations of the range polynomial for H fall from 403,438,077 to 100,862,595. Including D gives a decrease from 554,451,705 to 251,876,223. Interval, carry, product and signed-value computations continue during the first two messages. The first subsequent table write can occur [after 2 to 10 rounds](I0096-residency.md).

These counts compare changes confined to the first two checks using distributions. We next combined [sharing D samples](I0101-range-cost.md) with [third-round moments](I0102-moments.md). Accounting for eight-cell reflection, D has 4,064,646 and 3,981,745 distinct classes among 8,388,608 groups for Japanese and English respectively. Including the 14 components of H gives 5,010,828 and 4,962,869 classes among 12,517,376 groups. In both cases more than three million classes occur only once. Simply enlarging the address has limited benefit.
