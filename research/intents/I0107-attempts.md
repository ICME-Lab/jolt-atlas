---
id: I0107
from: [I0040, I0081, I0099, I0104, I0106, F0043, F0175, F0178, F0258, F0303, F0304, F0305]
keywords: [adaptive retries, Fiat–Shamir, challenge queries, union bound, soundness, FlashProve]
---

# When the same check can be retried, what counts as the cost of one attempt?

[I0106](I0106-pair.md) assumes one interaction. For file verification, one can generate candidates repeatedly and present only a successful one. A single interaction’s failure probability cannot serve as a guarantee for the file.

## Precedents and differences

- [Zhang et al. §3.2 and Appendix B](https://www.usenix.org/system/files/sec22-zhang-jiaheng.pdf#page=10) use a tree at the output layer to combine verifiers with different inputs and share the rest of the transcript. Theorem 3 covers the protocol defined there. Here request-specific messages and challenges occur even between shared challenges, and different points ultimately go to Akita.
- [Stage four of FlashProve’s soundness proof](https://github.com/anthropics/FlashProve/blob/main/lean/SOUNDNESS-PROOF-MAP.md) separates fresh challenge queries that let an invalid state pass from hash collisions. [Its theorem](https://github.com/anthropics/FlashProve/blob/main/lean/THEOREM.md) includes extraction of committed weights, query types and verifier query bounds. We borrow the counting approach. We must show that a response to the same query cannot later be attached to another state, including for verifier queries.
- [Akita’s security discussion](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/security.md) likewise counts additional queries for each Fold nonce tried. Treat attempts inside the PCS separately from application equation degrees.

## Isolated model

Consider a tree with responses drawn uniformly from a finite set. Based on prior responses, freely choose the next equation to try, an earlier branch to revisit and which request to try first. Assume that on every branch, the set of responses erasing an error and an upper bound on its size are determined before receiving the current response. If a reused response can never erase an error for the first time, counting only fresh responses suffices. [F0303](../Akita/Clients.lean) gives a counterexample without this assumption.

At a stage drawing several uniform field elements together, inspect a nonzero error expression that should survive into the next variables at some fixed remaining coordinates. If this yields a nonzero polynomial in the variables now drawn, losing all continuations at once requires hitting a root of that polynomial. When two users receive the same response, count the union of the two root sets. Different requests may have different roots.

The [implementation](../../bench/akita-opening-chain/research/qwen-fold/pair.rs) makes two draws per side for the embedding column and tags, 10 for the row check, three for position, range and mixing vectors, 24 for the main check and one for coefficients on the 84 down values. Of 40 draws, 24 are shared. Thus honestly constructing one batch requires 56 logical challenge vectors. Independent verification by two users recomputes the common part on each side. This differs from the 25 digests, hash function calls, permutations inside the sponge and attempts by an arbitrary malicious prover.

## Conditions required for this experiment

[Counting in a finite tree](../Akita/Attempts.lean) shows that if the bad set is fixed before receiving each response and occupies a fraction at most dᵢ/q, the probability of ever drawing a bad response is at most Σdᵢ/q even with backtracking. Here q=(2⁶⁴−59)². Pad vectors of differing lengths with unused uniform coordinates.

|Stage|Per-draw coefficient assuming fixed residuals|Reason|
|---|---:|---|
|User’s embedding column, position and digit table point|10, 5, 24 respectively|Total degree of a multilinear expression in the drawn coordinates|
|User’s row tags, equation tags and down coefficients|1 each|When a nonzero linear expression remains|
|Shared row|At most 4|Quadratic sum for a side with incorrect embedding, linear slice of remaining equations for a correct side. Sum the larger bound for each side|
|Shared main check|At most 18|Two requests with a degree-9 sum each|
|User’s remaining main check|At most 10|Degree-9 sum plus a possible linear slice of provisional plane evaluations in the last six rounds|

These are conditional bounds. For example, if the differences are X and X−1, the bad points are 0 and 1 respectively. Sharing a draw need not limit error to that of one request. Conversely, dependence of all equations on the same draw alone does not require summing all degrees. Sometimes it suffices to pick one fixed erroneous table and bound the event that its error disappears for every continuation.

We examined sensitivity under a hypothetical uniform bound of 24/q per fresh draw plus [challenge conversion](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/transcript.md) distance 2⁻¹⁶¹ per draw. The bound stays below 2⁻¹⁰⁰ through 11,184,810 draws and below 2⁻¹²⁰ through 10 draws. Crossing a threshold does not imply that cheating succeeds with that probability. Using the maximum degree at every stage gives a looser estimate than [F0305](../Akita/Clients.lean), which treats a single interaction stage by stage. Akita’s own discussion conservatively counts a term of 2⁻¹⁶⁰. Do not use this experiment’s counts for challenges internal to the PCS.

The largest unproved assumption is whether values extractable only after opening can be treated as fixed earlier. [Akita’s discussion of claim batching](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/transcript.md#the-loss-of-a-claim-batching-challenge) makes this distinction explicit. We also need a proof linking digests and the sponge to an ideal tree of draws, treatment of roots guessed in advance, extractor costs and composition with Akita. The table provides no security bit guarantee for the implementation.
