---
id: I0056
from: [I0022, I0052, I0053, I0054, I0055, F0005, F0051]
keywords: [Qwen3, bit permutation, row and column indices, sparse corrections, Fold shortness]
---

# Can swapping row and column bits of weights improve Fold shortness and recoverability?

Swap low bits of the row and column indices in each Qwen3 projection matrix. If both axis lengths are multiples of 1,024, exchanging the low 10 bits is bijective. In expressions reading rows and columns via products over bits, swap the order on the weight side as well. Keep the actual matrix product unchanged.

The goal is to keep rare corrections from concentrating in the same column, limiting both the sum of absolute values and the required degrees of freedom per column. More columns may contain corrections after the change. Bind the same layout in the initial commitment and opening, and account separately for data movement in ordinary inference.

## Layout search for a fixed model

In the [per-matrix results](../../bench/akita-opening-chain/results/qwen3-q10-fold.csv), maxsum8 is the maximum column sum of absolute values of h, max_ex_col the maximum nonzero count per column, and cols8 the number of nonempty columns. We kept layouts with maxsum8 below 8. Otherwise, in addition to the identity layout, we searched 385 contiguous bit swaps in lexicographic order, with width w from 1 to 10 and row and column starting positions i, j each from 0 to 10 − w. We compared the maximum absolute sum, maximum nonzero count, nonempty column count, sum of squares of column nonzero counts, and w + i + j, in that order. We minimized each quantity and kept the earlier layout on ties. For all corrections, we verified that repeating the swap restored the original positions while preserving row and column lengths.

Layouts changed for 153 matrices. Both the maximum absolute sum and maximum nonzero count dropped from 158 to 41. Nonempty columns increased from 102,123 to 117,359. If we can register everything except the signs and challenge coefficients lie in [−2,2], each response coefficient has absolute value at most 82 for any signs. Allowing arbitrary signed 4-bit corrections gives a bound of 656. Distinguish the proof with fixed original digits from constraints on a new witness received at the next recursion level.

Bit swaps need not preserve the cost of reading an arbitrary matrix row. For a read that factors into row and column terms, the same swap can transfer the product only when the coefficients factor by bit. Storing both inference and proof layouts increases memory use.
