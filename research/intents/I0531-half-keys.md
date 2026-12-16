---
id: I0531
from: [I0001, I0110, I0296, I0472, I0473, I0475, I0524, I0527, F2068, F2069, F3199, F3257, F3544, F3545, F3546, F3547, F3548, O0240, E00530, E03724, E03725, E03727]
keywords: [Akita, opposite halves, Gaussian norm, tuple key, coefficient packing, challenge subring, quotient ring, negacyclic convolution, low-bit digits]
---

# Can one use the two halves of the same word in a fixed tuple key?

At heights 2¹⁶ and 2¹⁸ the [four-bit roots](../observations/O0240-weak-pairs.md) have two stationary residues per physical word. A direct placement of four entries on distinct [stationary residues](I0475-orbit-divisor.md) of the same word would need four. The smaller ring inside a residue has another useful structure. Use the [short pair argument](I0296-orbit-projection.md) in the reverse direction, to extract several matched values at once.

## One match over an entire opposite pair

Work over P=2⁶⁴−59 and take ι=2296021864060584341, so ι²=−1. In one residue with carrier length 2m write a=lo+Xᵐhi for the difference between the field source and its matched table representatives. Require

    loᵢ+ι hiᵢ=0    for i=0,…,m−1.

This says Xᵐ−ι divides a. Hence it divides every product by a ring multiplier, even after reduction modulo X²ᵐ+1. Suppose that on the [surviving certificate](I0473-weak-checkpoint.md) an integer vector e represents this product, with eᵢ²+eᵢ₊ₘ²<P. The Gaussian norm is divisible by P. It is therefore zero. For a unit multiplier the whole discrepancy a vanishes in the original ring. Every matched value has been recovered. Testing a bare half without the twist would lose the stability under multiplication.

## Several stationary residues

Take k complete words with the same unit g. On each matched discrepancy let g·aⱼ be represented by an integer vector eⱼ of coefficient magnitudes at most B. [I0527](I0527-weak-pairs.md) supplies B=Z+LR for a weak product with cap Z, multiplier mass L and matched values bounded by R. Independent units may have to be crossed, enlarging B. Now use the scalar key at each index i

    Σⱼ Kʲ(vⱼᵢ+ι vⱼ,ᵢ₊ₘ).

Require 0<K, B<K and 2(Σⱼ KʲB)²<P. Apply the preceding argument to the mixed discrepancy. In each coefficient of its product a zero integer combination forces all components to be zero by radix descent. Then cancel g on each full word separately. The conditions allow a priori unbounded field sources. They require the correct matching and short products on the same complete words with any padding covered. See [F3569–F3573](../Akita/HalfKeys.lean) and [the audit](../../bench/akita-opening-chain/results/half-keys/axioms.log).

- At k=1 the Gaussian norm condition holds for B=1108343775+255·32768. A full Cartesian product of two signed 16-bit sets would have 2³² entries, so the price is attractive for smaller alphabets or a justified small support. For two bytes a 65536-entry dictionary covers all possibilities.
- At k=2 take B=37351 and K=37352. This covers the four-bit profiles at all three tested heights. Choose two residues of the same word. Place the four entries at the two opposite pairs. This requires a single 65536-entry dictionary for the full four-nibble alphabet.
- An unused coordinate needs an authenticated constant or a separate proof. The result alone gives no cost advantage for the general triple with unequal digit alphabets.

For k=2 and adjacent paired residues with a power-of-two stride, the high bit in the carrier and one bit of the residue specify the four places. The terminal is linear with tensor weights (1,ι) and (1,K) on these bits and the occurrence weight on the remaining indices. With full Boolean support these two factors can each be normalized to an equality direction by dividing by their respective sums, paying the known product of the sums outside. Check the actual indexing, masks and all other simultaneous queries. Arbitrary padding or a shared terminal can change that cost.

The procedure spends one lookup per tuple. It still needs the original short sources, both pole comparisons when used, the count checks, the linear terminal and the scheduled Akita openings. This is neither a change of the PCS nor a proof of the complete protocol.
