---
id: I0461
from: [I0087, I0460, F3150, F3151, F3156, F3157, F3158, E03267, E03269, E03272, E03276]
keywords: [adaptive response, challenge erasure, soundness, divisibility, row denominators, binary filter, finite counting]
---

# How many pairs of filter families admit any short response?

The [one-row lift](I0460-row-divisibility.md) compares two responses. The responding prover sees both complete challenge families before choosing the answer. Fix the matrix first, then consider all challenge pairs admitting at least one passing list. Allow even lists with more coefficients than the protocol should accept.

## Count by replacing a recoverable word

Let Ω=(I→D)×(J→D) for the nonempty finite word alphabet D. Let S be any subset of passing pairs. Fix one offending row i and a column j witnessing it after cancellation. For a pair from S and an arbitrary fresh word, make one of two records.

1. If the row polynomial is zero modulo the witness prime, replace column word j with the fresh word.
2. Otherwise replace row word i with the fresh word.

Keep the branch. In each branch, the missing word is unique given the rest by F3156 or F3158, respectively. The new word itself is readable at its recorded location. Thus S×D injects into Ω⊕Ω. This proves |S|·|D| ≤ 2|Ω| including possible adaptive answers. There is no union over rows, columns, prime factors or accepted lists.

## Checked scope

[F3159–F3163](../Akita/FilterCount.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/filter-count/axioms.log) cover the matrix difference, counting argument, reduction to an original offending row and specialization to b=129. The result for the complete binary alphabet bounds the fraction by 2⁻¹²⁸ under independent uniform word choices. A proof-field equality for that row and the stated coefficient bound are hypotheses. Equal row and column alphabet sizes suffice even if their injective encodings differ. A sparse encoding can zero-pad its shorter side. The current convolution bound still charges the padded length.

A verifier cannot afford to reconstruct the matrix to check all coefficients. The exact test must be connected to a fresh random evaluation, an authenticated reduction and the actual proof system. Choosing a point before binding the proposed coefficients changes the problem.
