---
id: I0088
from: [I0010, I0013, I0038, I0052, I0069, I0086, F0069, F0166, F0180, F0193]
keywords: [sumcheck, octal digits, reflection symmetry, quadratic forms, Fold]
---

# Can we combine the first two folds by using low-bit digits and signs separately?

See the [proved identities and counterexamples](../Akita/WordFold.lean) and the [experimental Prefix](../../bench/akita-opening-chain/research/qwen-fold/response.rs). Here we study the sumcheck that produces evaluation claims for Akita. Akita’s internal Fold operates over a ring and is a separate procedure.

Each cell has eight possible values, −4..3. Write dᵢ for group i of four cells and fold each group with the same four-component coefficient vector v. The first round uses the two sums with v=(1−x,x,0,0) and (0,0,1−x,x), then the second uses v=((1−r)(1−x),r(1−x),(1−r)x,rx). Here r is the first challenge and x the evaluation point of the polynomial currently being sent.

## Which information can we discard?

- The numerical term D·(L+qD) needs signs. If q is shared across the four cells, the 16 entries Mₐᵦ=Σᵢ dᵢₐ(Lᵢᵦ+qᵢdᵢᵦ) suffice to compute vᵀMv. L decomposes into products of plane coefficients and row equality weights, constants and reads of nine digits per winner. This avoids materializing a huge L.
- The range term R(d)=s(s−2)(s−6)(s−12), s=d(d+1) is invariant under reflection d↦−1−d. If the coefficients sum to 1, simultaneous reflection of the entire group commutes with Fold. Collapse the 64 two-cell patterns into 32 classes and the 4,096 four-cell patterns into 2,048 classes, summing equality weights within each. The second distribution yields the first set of class sums. This works even without injectivity.
- Discarding signs before folding digits makes the numerical value unrecoverable. Computing s for each cell first and folding the images also fails to produce the current R. Keep the original signed digits for later rounds.

[Akita’s existing method](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/opaque/sumcheck/digit_range/direct_range_leaf/octet_prefix.rs) also aggregates equality weights by image. Here the same proof includes an equation reading numerical LLM values. Using a signed matrix just for that part lets us retain reflection for the range check.

## What did we save?

For 2²⁴ cells and nine points per round, the number of evaluations of R drops from 9(2²⁴−1) to 9(32+2048+2²²−1). The direct method initially holds three full quadratic extension field tables D,L,eq, taking 768 MiB. The experiment builds a 64 MiB D after two folds and keeps separate tables of short coefficients. Enumerating all eight-cell patterns for round three already exceeds the number of pairs.

On the [same six cases](../../bench/akita-opening-chain/results/qwen3-fold/response.csv), proofs matched the direct method byte for byte. The savings cover this local computation only. The original digits, aggregation, weight contraction, subsequent accesses and Akita’s own commitments and openings remain. Improvements in time and peak memory have yet to be measured.
