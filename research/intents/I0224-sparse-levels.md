---
id: I0224
from: [I0001, I0154, I0186, I0187, I0216, I0218, I0221, O0075, F0734, F0735, F1152, F1163, F1511, F1517]
keywords: [LogUp-GKR, product tree, sparse checkpointing, in-place folding, memory peak, upper cut, paired lookup, replay]
---

# Can a tree of size almost 2N use at most 5N/4 entries without another visit to the witness?

[O0075](../observations/O0075-paired-memory.md) leaves two upper trees of about two GiB each at separate points of the same producer. One consists of 2²⁶ scalars and their ancestors. The other starts with 2²⁵ fractions of two extension values each. The paired local fraction subtrees also store three levels of widths 2²⁵, 2²⁴ and 2²³. Try [checkpointing by recomputation](https://arxiv.org/pdf/1604.06174#page=2) and [streaming the first sumcheck round](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf#page=8) on these existing rows. Do not revisit the attention or projection data to build a missing row.

## Reconstruct two internal rows

Keep the bottom N entries. Skip the rows of length N/2 and N/4. Build the row at N/8 directly from disjoint octets and keep all its ancestors. For a three-level local tree keep the bottom alone. At each omitted row, reconstruct four consecutive entries by exactly the same ordered binary operations on eight or sixteen bottom entries. The scalar operation is multiplication. The fraction operation is addition with the two denominators multiplied and the numerator cross-multiplied. Raw pairs must agree even when a denominator is zero.

The previous two raw endpoints determine the constant and linear terms of the weighted round. Accumulate only its curvature from the four virtual entries. After the draw, reconstruct them again and emit the two interpolated entries. Use [F0734 and F0735](../Akita/WeightedRound.lean). Never replace the folded parent by a product of folded children. The two omitted rows have different new challenges. The low and high axes, eighth dummy pair, group boundary taps and original reduction schedule must survive unchanged.

## Overwrite a large materialized row safely

Compress each quartet to a pair. Copy its first quartet before writing the first pair. If the first p output entries are complete, read the disjoint source interval from 2p to 4p and write the next p entries starting at p. Double p. Each step parallelizes independently and leaves all later reads intact. Use this method on large vectors, including the restored residual and attention checkpoints of [I0221](I0221-paired-memory.md).

Above the omitted rows the sum of retained sizes is below N/4, including the top. Once consumed, the temporary row at the first interpolation is at most N/4. Release the former rows before starting the latter. This calculation counts tree values only. Measure equality factors, allocator effects and actual process peaks separately. Compare dense, overwrite alone and both changes with identical public bytes. The reader, challenges and soundness accounting should need no changes.

## Algebra and space

[F1540–F1550](../Akita/SparseLevels.lean) give the aligned address proof without associativity, the two first-round identities, a counterexample to swapping merge and interpolation, the prefix invariant and the slot bound. The [axiom report](../../bench/akita-opening-chain/results/sparse-levels/axioms.log) covers the eleven statements. Correct instantiation of the slot and lifetime hypotheses remains a property of the implementation.
