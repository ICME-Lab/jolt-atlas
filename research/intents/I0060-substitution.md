---
id: I0060
from: [I0007, I0009, I0043, I0052, I0053, I0055, I0058, I0059, F0005, F0057, F0063]
keywords: [response substitution, linear maps, sparse corrections, Akita Fold, inner commitments]
---

# Can all check equations read short digits directly without storing or reconstructing the response?

If the desired response is z = z₀ + T a and H collects all linear maps used later, the checks need H z₀ + (H ∘ T) a. The map from a to z need not be injective. Recovering a from z alone has different requirements. Prove that every admissible a respects the bound on z and that honest responses have this form. Also investigate whether the verifier can evaluate the coefficients of H ∘ T cheaply.

Among [Akita equations (12)–(15)](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md), opening consistency requires the weighted sum of digits, while inner commitment consistency requires responses for individual digits. We must retain the latter. Binding on the outer and opening sides, the commitment at the next recursion level, and norm and range constraints also remain.

The [substitution theorem](../Akita/Sparse.lean) encodes signs as b ∈ {−1, 0}, giving correction m(1 + 2b) for known magnitude m. Taking the negacyclic shifts for each position as columns of T guarantees the absolute bound for any b. Retaining signs requires positions and m to be public information bound to the model, so it cannot keep all values private.

In the I0056 layout, the dense response for corrections has 286,720 × 64 = 18,350,080 coefficients, or 7,510,976 for nonempty columns alone. Signs alone require 574,888 values. Fully expanding corrections involves up to 574,888 × 41 = 23,570,408 nonzero contributions. Having the verifier scan them every time hurts succinctness. The previous Akita configuration for Qwen3 used 4 digits of width 16 bits for weights. This comparison is confined to the proposed layout.
