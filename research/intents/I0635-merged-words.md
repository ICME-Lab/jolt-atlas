---
id: I0635
from: [I0001, I0626, I0634, F4271, F4272, F4273, F4274, F4311, F4312, F4313, F4314, F4316, F4317, F4318, F4319, O0340, O0341, E04528, E04530]
keywords: [mixed alphabets, typed vocabulary, high counts, joint product, signed pair curve, affine trials, CUDA, proof bytes]
---

# Can the two alphabets share one reduction and one trace read?

The [offline comparison](../observations/O0341-wide-words.md) makes an 18-bit low word attractive. The word is virtual. Keep physical signed words short and give every position in the 149 output tiles the same non-base field mark, including padded zero positions. Keep the other words unmarked. For heights below 256 use the existing narrow path. Check the shared protocol at heights 256, 512 and 1024, treating proof arithmetic and reader time as part of the decision.

## One table over sixteen low bits

First 32 columns encode ordinary counts, least significant bit first. For d from 0 through 23, columns 32+4d+b with b from 0 through 3 encode bit d of counts for wide keys b·65536+i. Include padded zeros. Expose exactly nine sorted wide keys, with repetition, each giving another 2²⁴ copies. Fill unused entries with 2¹⁸. Bind them and the full trace before both product challenges. Constrain the high mass by the number of wide positions. For H real entries the fixed table degree is

    D = 65536(2^32−1) + 262144(2^24−1) + H·2^24.

Subtract the total occurrence count for the dummy exponent. For each trial recombine the ordinary roots and each wide block with separate powers starting at one. Multiply by the repeated product of public marked factors to power 2²⁴. No division by a possibly vanishing factor is needed. Verify a single 256-root 16-level descent and derive the affine coefficient using the correct slab and mark at the original 10-bit channel point.

## Reuse the short field kernels

All eight inputs per first-layer curve come from one plane. Translate both poles in the marked planes, even in the recomputed parents. A block may traverse both alphabets. In the pair curve, separate the constant, linear and quadratic terms and account for translation before combining mixed partials. Bound the 72-bit intermediate before reducing it. Price the wider storage, extra traffic, bound checks and count reads. No host pass may build the new table.

For the existing registration limit R≤2048 take M=8175 and test the energy bound after reading s. Use min(M, floor((2^32−1−514068800)/s)). Keep the same selected error check e≤16 and the exact ceiling. Check for accidental mixing of the old and new word widths with freshly generated inconsistent packets.

The [prior estimate](../../bench/akita-opening-chain/results/qwen35-transfer/wide-merge.csv) allows 4608 extra application bytes per lane plus 32 for each extra plane and 36 shared bytes. This predicts 980381 bytes at constant native size on the greedy vector. It also predicts a loss at 257 sources. Leave a data-dependent choice for later. The first comparison should charge the wide table whenever its public shape calls for it.
