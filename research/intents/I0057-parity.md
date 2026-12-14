---
id: I0057
from: [I0024, I0052, I0054, I0055, I0056, F0051, F0052]
keywords: [negacyclic Fold, parity, binary elimination, bit masks, Q10 corrections]
---

# Can we use the signs in negacyclic Fold to recover the digits that actually occur?

Fix the positions of nonzero high corrections at model registration. Within a column, each correction contributes a length-64 challenge shifted negacyclically by its position. Only when the sum of absolute values rules out modular wraparound do we lift back to integers and take parity. This removes negative signs and terms of absolute value 2. The remaining columns are rotations of a 64-bit mask marking positions of absolute value 1.

If the columns of this binary matrix are independent, we can repeatedly solve for the low bit, subtract its contribution, and divide by 2. Binary values require just 1 pass. For dependent columns, retain some digits directly. Who checks the challenge-dependent rank and when? Is this cheaper than regeneration, and under what conditions does it also work for malicious inputs?

## Checks for each set of challenges

For each column in the [layout data](../../bench/akita-opening-chain/results/qwen3-q10-fold.csv), row t contributed c_{⌊t/64⌋} X^{t mod 64}. We used successive outputs of Python's random.Random(82380415).getrandbits(128) in 8 batches of 48 challenges. The low 41 bits supplied signs. Dividing the remaining value by binom(64,31), we used the remainder to choose 31 positions of absolute value 1 and the quotient to choose 10 positions of absolute value 2 from the remaining 33, in [colex order](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/transcript.md#sparse-fold-challenges). We shared each batch across matrices without norm rejection. The test did not simulate Fiat–Shamir.

For each column, we processed rows in ascending order and used binary elimination to clear the highest set bit in each mask. original_anchors and swapped_anchors sum the differences between column count and rank over the 8 trials. Before swapping, each trial required 293–297 additional coordinates across 9–11 columns. After swapping, the difference was 0 for all 117,359 columns × 8 trials. This gives no guarantee for all future challenges.

In the first trial after swapping, we computed actual negacyclic products over the integers and recovered all 574,888 nonzero corrections. For columns containing only magnitudes of 1, we added all column vectors to z, divided by 2, and solved for the signs in 1 pass. This covered 567,920 corrections. We recovered the rest in 4 passes from the low bit upward and converted back to signed values. The maximum absolute response value was 26. We assume public positions and digit constraints. Binary dependence indicates a limitation of this recovery method. It does not establish a collision over the original prime field.
