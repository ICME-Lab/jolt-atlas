---
id: I0322
from: [I0216, I0256, I0287, I0321, F1468, F1472, F2281, F2282, E02526, E02527, E02528]
keywords: [grand product, histogram, repeated roots, multiplicity, typed residuals, marked maximum, two independent poles]
---

# Does the ordinary histogram comparison suffice for the anchored tags?

For [I0321](I0321-anchored-tags.md) the local argument uses one matching residual per occurrence and a lower bound on the number of matched markers. A scalar product test can supply both conclusions, even though the verifier never learns a matching permutation.

## Before the poles

Fix the input addresses and their decoder, the scores and the common field reference within each row. For each live cell form the conceptual key k=m−s−a+κt. Require at least one decoded marker in each row and no more than H markers in total for H nonempty live rows. The count test on those inputs remains a separate proof.

Bind nonnegative integer counts for the permitted ordinary residuals (r,u), u<M, and require total mass N−H for N live cells. The second multiset contains that many copies of r+κu together with H copies of κM. This last factor needs no witness. It contributes (z−κM)^H. For example the [binary count construction](I0256-binary-trace.md) requires Boolean digits and an integer lift of the mass. Submitting arbitrary field counts does not give this model.

## Formal identity and random tests

For a multiset A write P(A)=∏ₐ∈A(X−a). The multiset of roots of P(A) recovers A with all repetitions. If the two polynomials match, give every occurrence with k=κM the marker explanation. At least H such occurrences exist. Other occurrences have some ordinary explanation by membership. These choices suffice for the count and separation argument. In particular no inverse table or commitment to a permutation is needed.

Two fixed distinct multisets of respective sizes n and m give at most max(n,m)² accepting pairs of poles. Indeed the difference is a nonzero polynomial of degree at most max(n,m), and both coordinates must lie among its roots. For independent uniform poles over a field of size q and equal total mass N this costs at most N²/q². Formal multiplicities are retained even in small characteristic. An integer proof of counts still requires its own bounds.

[Theorems F2285–F2289](../Akita/TaggedProducts.lean) and [axiom checks](../../bench/akita-opening-chain/results/tagged-products/axioms.log) include the implication from matching to a true score and an allowed gap in every row. For a fixed false conclusion at least one premise must fail or the multisets differ. Charge the reductions and the authentication of both products separately. In particular an arbitrary prover message claiming a product value is insufficient.
