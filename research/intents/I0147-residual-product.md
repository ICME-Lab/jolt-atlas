---
id: I0147
from: [I0001, I0094, I0111, I0140, I0145, I0146, F0655, O0002, O0004, O0005, O0006]
keywords: [residual differences, product tree, GKR, normalization, Akita opening, multiplicities, RMSNorm, high correction, Twist and Shout, LogUp-GKR]
---

# Can we check differences of public corrections and open 57 stages of normalization and residuals together?

This uses the [O and D residual keys and R16 ranges in FlashProve §11.2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L599-L618) and its [product-tree approach](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L653-L684). O here is the rounded result of the output projection. The tensor o inside qa is its input. The 24-bit normalization split, the proof of the high-part differences and the grouping of Akita evaluations are choices for this Q10 model.

Some states in [O0005](../observations/O0005-high.md) exceed 23 bits. Split each value as x=l+2¹⁶h with signed 16-bit l and |h|≤127. Checking |h′−h|≤127 between consecutive states too gives |x′−x|≤127·65536+65535=2²³−1. Only coordinates needing corrections require high difference checks. Accepting larger high parts would require separate conditions.

## Four ranges proved with one table

Bind the 57 states X across layers, their normalized Y and high parts A of the 24-bit remainders in Akita. Match the first X to the embedding. Use the final Y to check all vocabulary candidates. Publish the sum of squares S for each row and verify it by sumcheck. Given the true S, the square root h=⌊√(4S+4295)⌋ satisfies 2|X|≤h. This gives a small bound on the product of X with the scale σ determined by h.

All four lookups in [I0146](I0146-residual.md) are unweighted. Comparing the existing product check in [Twist and Shout §2](https://eprint.iacr.org/2025/105.pdf#page=13) with [LogUp-GKR](https://opencryptology.org/2023/1284), we choose the product. This avoids a separate fraction numerator per checked table entry. Check that the sum of public multiplicities mᵥ equals the table element count. Use one set of m for the whole model. With all leaf values xᵢ fixed, draw challenge z and compare

    ∏ᵢ (z − xᵢ) = ∏ᵥ (z − v) ^ mᵥ

If even one distinct out-of-range value occurs, substituting it makes the left side zero and the right side nonzero. Repetitions are allowed. Inferring polynomial equality from the product check incurs degree-dependent error. With 57 stages, 1,024 rows, width 1,024 and four types, the degree is at most 239,075,328. Fix m before drawing the challenge.

## Verifier and communication

Process the product tree one stage at a time to limit peak memory. Even if GKR leaves return different points by stage, each stage’s coefficients separate into row-only and column-only factors. Combine matrix product output evaluations for residual differences, Y evaluations, GKR endpoints and sums of squares of X in one sumcheck. Finally align low X,Y and A across all stages at a common evaluation point and open one group once.

Return to the existing weight check the total weighted differences for O and down at the initial time and output challenges. After drawing 10 column coordinates for the dot products, return time and column evaluations of Y for all stages. Points derive from the same challenges as the main proof. Exclude positions unused by the response from vocabulary evaluation. Include communication and time for a new Akita opening separate from the original weight and digit proof.

At 1,024 positions, 171 arrays of 16-bit values total 358,612,992 bytes. The product check adds computation and memory costs. The verifier receives corrections, sums of squares and table multiplicities. Even with a smaller commitment, check whether these transmissions, opening and verification time actually decrease.

## What the end-to-end test established

[Residue.lean](../Akita/Residue.lean) proves the integer bounds and the fixed-polynomial collision bound. [The optional implementation](../../bench/akita-opening-chain/research/qwen-fold/residual.rs) sends counts, sparse corrections, energies and a commitment before the weight challenges. It uses the same contraction of each consecutive state difference as the O or down update at the weight check. At the end of the ten column rounds it supplies the normalized input evaluations at those coordinates. A second transcript anchored to the first reduction checks the range products, energies and the two sets of evaluations. One opening covers 171 polynomials at the final point. The first state matches the registered embedding read. The last normalized input supplies the vocabulary check. Cover mode also sends its full rows.

The [seven paired runs](../../bench/akita-opening-chain/results/normal/compare.csv) include six layouts. Every paired inference retained the original digit commitment and byte-identical Q,K,V. Both encodings passed in fresh verifier processes. The portable reader also accepted all seven state proofs. Two archived controls were accepted and [53 changes](../../bench/akita-opening-chain/results/normal/rejections.csv) were rejected. See the [reproduction steps](../../bench/akita-opening-chain/research/normal/README.md).

| Request | Transfer before → after, B | Prover cold, s | Prover peak, decimal GB | Verifier cold, s |
|---|---:|---:|---:|---:|
| 1,024 + 1 | 357,236,597 → 242,460,950 | 23.36 → 32.49 | 3.33 → 4.31 | 2.96 → 2.24 |
| 1,017 + 8 | 357,079,773 → 242,133,602 | 23.90 → 33.38 | 3.35 → 4.40 | 2.90 → 2.24 |
| 24 + 1,001, prefix | 356,792,992 → 241,940,235 | 28.77 → 38.37 | 4.08 → 5.12 | 2.99 → 2.29 |

These are individual runs on one Mac. The reduced transmission comes at a substantial prover cost. [O0008](../observations/O0008-residual-tradeoff.md) identifies the remaining public data. Neither privacy nor full protocol soundness follows from the integer lemmas and acceptance tests. No changes to the low octal digits of the original rounded matrix products were necessary for this comparison.
