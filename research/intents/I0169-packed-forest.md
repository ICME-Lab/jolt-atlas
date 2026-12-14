---
id: I0169
from: [I0001, I0148, I0149, I0150, I0152, I0154, I0156, I0158, I0159, I0164, I0167, I0168, F0692, F0702, F0752, F0754, F0756, F0757, F0758, F0760, F0762, F0784, F0794, O0020, O0022, O0032]
keywords: [dyadic forest, heterogeneous lookup, batched GKR, affine key, centered gap, signed quotient, LogUp-GKR, communication]
---

# How many separate product trees does a committed attention trace need?

[O0032](../observations/O0032-multiplicities.md) measures more than a megabyte of QA reduction messages for a 1,024-row request. The residual reduction adds 148,512 bytes. Both totals include other messages. Preserve every checked row, every histogram and all Akita schedules of [I0168](I0168-channel-slots.md). Seek a reduction in the tree messages and the prover's reads of short quotient words.

## Prior work

- [FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L733-L746) groups calls by powers of two. [§11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L724-L752) writes the lookup keys as affine forms including the score products. Reuse both ideas with our folded causal rectangle and the divisor of the Q10 calculation.
- [Expander](https://docs.polyhedra.network/expander/prover_internals/gkr/) treats repeated wiring as a separate coordinate. Here two pairs of layers have identical fraction wiring, while the scalar calls have different lengths. [Lasso's description of Quark](https://eprint.iacr.org/2023/1216.pdf#page=38) gives an alternative based on committing to internal product nodes. Such a commitment would require accounting for full-field extension values and their Akita encoding.
- [I0156](I0156-paired-trees.md) restricted the largest tree to its predecessor's size. That was a workspace experiment. [I0158](I0158-key-fold.md) and [I0164](I0164-product-leaves.md) allow the bottom to remain implicit. Check actual process peaks when increasing the size of individual trees.

## Aligned scalar calls

For each histogram at height T, sort its calls by decreasing power-of-two length. Every layer supplies three blocks with 128, 64 and 8 planes of 128T entries and another block of 8T² remainder words. Use the largest power of two allowed by the remaining length and a cap of 65,536T leaves. Each call starts at a multiple of its length because every predecessor has a length divisible by that length. The total of the remaining shorter calls reaches a tree boundary exactly whenever it reaches or exceeds it. Avoid padding, splitting and crossing histogram boundaries. Use the same rule for groups of at most 16 residual stages.

Each mixed terminal z − claim has one coefficient per call given by the high coordinates of the tree point. The call consumes the remaining low coordinates. When the consumer is a gap read, transmit the centered gap G and bind it by the existing dot product sumcheck and terminal checks. At this call's local point the remainder is G − 65,536 (Q + 32,768) with Q the signed quotient read. Charge its constant part to the mixed target and its quotient part to the same reader as [I0159](I0159-quotient-reads.md). The prover can derive G from the two endpoints of the first gap round. This removes a separate full read and fold of the quotient vector, while the later quotient projections and the lookup remain. Draw the tree's mixing coefficient after all its gap messages. An unbound gap would allow a compensating change of quotient.

## Four layers of fractions

Interleave the existing layer pairs at the low bit and concatenate two such pairs at the high bit. The two final children are each a blend across the high bit. Check their numerator and denominator coordinates separately with fresh coefficients. Weight both the source read and the claim with the high-bit weights, whose sum is one. Never interpolate the ratios. Share the same coordinate for the two blended children without assuming independent challenges. Keep all support, maximizing-key, terminal and count checks.

At T = 1,024 each seven-layer block now has scalar depths 26, 26, 26, 25, 22, 21, 20. Residual groups have sizes 16, 16, 16, 8, 1. Seven trees of depth 25 replace fourteen fraction trees of depth 24. Use F0760 to predict the difference, then check actual serialized messages, independent verification, malformed examples, fresh witnesses, run times and memory. Treat each electronic transcript and every security estimate separately from these algebraic identities.

## Results

[F0918–F0933](../Akita/PackedForest.lean) establish alignment, the mixed terminal identities, the role of the high coordinate in the fraction test and the cost formulas. [O0034](../observations/O0034-packed-forest.md) compares the resulting packets and records the work still spent on the hierarchical products. See [the replay instructions](../../bench/akita-opening-chain/research/causal/README.md#check-packed-range-and-fraction-calls) for the two kinds of tests.
