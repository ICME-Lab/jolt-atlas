---
id: I0175
from: [I0001, I0148, I0150, I0154, I0156, I0164, I0167, I0169, I0172, I0174, F0757, F0760, F0784, F0834, F0835, F0836, F0878, F0879, F0884, F0886, F0887, F0888, F0889, F0890, F0919, F0920, F0921, F0922, F0931, F0932, F0933, O0032, O0034, O0036]
keywords: [batched GKR, multiple roots, independent shifts, histogram, grand product, count planes, shared terminal, workspace limit]
---

# How much of the range proof can be shared across independent histograms?

[O0034](../observations/O0034-packed-forest.md) groups calls inside each histogram. The largest proof has four scalar histograms of seven layers. Each group owns three depth-26 products plus four smaller products of depths 25, 22, 21 and 20. There are also two normalization products in the first group. Each count table has 32 roots. Keep the original challenge per histogram, count constraints and denominator checks. Share only the reductions showing that those individual products are correct.

## Existing work and the remaining cost

[FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L733-L746) exploits the power-of-two geometry of calls. The [GKR grand product](https://people.cs.georgetown.edu/jthaler/Jolt-paper.pdf#page=41) and [batching multiple evaluation claims](https://jolt.a16zcrypto.com/how/optimizations/batched-openings.html) are established tools. [I0167](I0167-multiplicities.md) and [its implementation](../../bench/akita-opening-chain/research/qwen-fold/counts.inc) already join 32 roots with five fresh variables. Apply this to equal-depth subtrees across the histogram boundary. The complication here is that each block uses a different shift z, including during the two rounds evaluated directly from 16-bit words in [I0164](I0164-product-leaves.md). A full extension vector of shifts or shifted leaves would reintroduce a large allocation.

## Proposed reduction

1. Concatenate equal-depth trees as contiguous blocks, using a high address for the block. Keep the 12 largest calls separate. Pair the depth-25 subtrees. Group the depth-22, depth-21 and depth-20 subtrees in fours. This neither adds leaves nor exceeds 2²⁶ leaves in one invocation. At the other two heights there is only one histogram.
2. Send each root in its specified position. Use it in that histogram's original product equality. Sample the high coordinates after all roots for this invocation. The weighted parent and the first two endpoints follow from this list. A product of the roots alone would lose their order. For count panels keep every individual power of two and the per-block total.
3. Use the original weighted rounds. For the last layer compute the short-word coefficients within each block with its own shift. Sum these coefficients with the high equality weights of the current parent point. When reconstructing the folded vector use the original block shifts again. The shift cancels from the first difference within a block, but occurs in the second slope. Do not combine the slope's public and private factors independently.
4. At the new terminal point subtract the projected shift. Address each scalar call with its high weight and original low point. Bind the gap correction and centered quotient exactly as in [I0169](I0169-packed-forest.md). For counts, share one random coefficient for the projected table read and apply the final block weight to each counter. Keep independent challenges for bitness, totals and support. Avoid division by the high weights. In particular a vanishing weight does not authorize skipping that histogram's separate product equality.
5. Reuse the same Akita schedules, early commitments and masks of occupied correction slots. Require independent verification on the same requests, a reference using separate folds, malformed root and endpoint tests, and measurements of actual communication, working storage and arithmetic. Which verifier and prover costs survive this change?

At total depth n with 2ᵏ roots for 1 ≤ k < n the predicted message length is 2ᵏ + n² − k² extension elements. The four groups of short products fall from 7,832 to 2,943 elements. Four 32-root tables of 448 elements each become one 128-root table of 608. The expected difference is 97,168 bytes at height 1,024 before changes in the final opening. This says nothing about gains from parallel hardware or the security of the full noninteractive composition.

## Result

On [the 1,024-row requests](../../bench/akita-opening-chain/results/joined/sizes.csv) the shared roots removed 97,168 bytes from the attention transcript in addition to the late table. The effect is zero at heights 64 and 256 where the small tree layout is unchanged. [O0045](../observations/O0045-combined-opening.md) checks the transition from two openings to one independently of the tree layout.
