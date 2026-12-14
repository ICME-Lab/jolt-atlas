---
id: I0099
from: [I0036, I0052, I0058, I0081, I0086, I0089, I0096, I0097, I0098, F0175, F0176, F0181, F0232, F0241]
keywords: [tied embeddings, row challenges, vocabulary projection, quadratic sumcheck, partial sums]
---

# Can the embedding check supply row challenges for vocabulary projection and eliminate a reread of the vocabulary table?

Embeddings and vocabulary projection share matrix W. Previously we randomly contracted vocabulary rows first and reread groups containing input IDs once the column point u became known. In the 28-layer Japanese and English examples the inputs used 18 and 19 distinct IDs, touching 12 and four tiles of 1,024 rows respectively. Grouping 16 tiles together meant rereading eight and three groups, or 256 MiB and 96 MiB.

## Changing the order

After fixing public embedding values, draw a column point h and a coefficient per input position. For row i of tile t, sum coefficients with the same ID to obtain Sₜ(i). Provided the vocabulary side uses the same weights, process the following sum rows first in 10 rounds of quadratic sumcheck.

`Σₜ Σᵢ Sₜ(i) Σⱼ Wₜ(i,j) χₕ(j)`

The point r determined round by round becomes the output row challenge for every layer. Add the product of Sₜ(r) χₕ(j) and a coefficient λ chosen after the last message to the column coefficients used by the other vocabulary projections. All weights then open at a common point. Choosing λ before binding the embedding risks cancellation.

## Changing the reads

For the first m bits, only blocks of B=2ᵐ rows containing selected IDs need column dot products. Blocks with identically zero S in a given round contribute nothing to the product. After m rounds contract W at the low-bit point to form 1,024²/B partial sums per tile. For the remaining 10−m rounds, use S folded at the low-bit point and the same partial sums contracted over columns against h. Once the high-bit point arrives, complete vocabulary row contraction from the stored partial sums.

At B=128, initial row accesses cover 14 blocks for Japanese and eight for English. Partial sums are needed for 12 and four tiles. Zero-pad the last partially filled tile. Keep the original weights and variable order unchanged. This adds 10 serial dependencies and 20 quadratic samples.

The [separation identities and error calculation](../Akita/SharedRows.lean) distinguish an erroneous input embedding from a correct embedding with errors in other constraints. In the first case the initial stage contributes 11/q, the 10 sumcheck rounds 20/q and the merge 1/q. In the second case r itself is independent and uniform even with adaptive messages. The remaining error polynomial contributes 25/q and cancellation against a terminal embedding error another 1/q. The larger of these two paths gives 32/q. Subsequent steps retain the existing 223/q. For q=(2⁶⁴−59)², 255/q + 42·2⁻¹⁶¹ < 2⁻¹²⁰.

This bound covers interactive arithmetic under the [conditions for each check](I0081-tagged.md). Lean checks individual equalities and inequalities. Security across all implementation paths and Fiat–Shamir remains unproved.

## Results

See [rows.rs](../../bench/akita-opening-chain/research/qwen-fold/rows.rs) and [verification results](../../bench/akita-opening-chain/results/qwen3-fold/checks.log). For identical weights and inputs, compare dot product terms beyond ordinary contraction. With A touched tiles and D selected blocks of B rows, the initial count is D·B·1,024. The split takes A·(1,024/B)·1,024 and final composition takes the same number. At B=128 this gives 2,031,616 terms for Japanese and 1,114,112 for English, previously 134,217,728 and 50,331,648 respectively. Coefficient generation, quadratic row sumcheck and partial sum reads are additional.

- The previous implementation reread vocabulary groups on top of 1,275,068,416 bytes including padding. The new input takes one read of 1,191,968,768 bytes excluding padding or 598,329,536 bytes with the [address table](I0097-fixed-keys.md). Selected tiles held locally occupy 24 MiB and 8 MiB for Japanese and English, and retained partial sums 1.5 MiB and 0.5 MiB. Weights held by Akita and internal scans for opening are separate.
- The Japanese proof grew from 9,145,452 to 9,145,830 bytes and the English proof from 9,497,709 to 9,497,896 bytes. The 20 samples add 320 bytes, but opening length varies with the challenge sequence. Weight order, registration and request tables stay unchanged while reduction and opening differ.
- Splits at 5, 7 and 10 bits using masks and the original integer tables yielded byte-identical row-first proofs. Changing input bits 0, 7 and 10 individually and regenerating proofs invalidated the embedding claim. The [next layout](I0103-aligned.md) also addresses Akita’s own scans.
