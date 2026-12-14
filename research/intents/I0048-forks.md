---
id: I0048
from: [I0009, I0040, I0043, I0044, F0007, F0020, F0026, F0028, F0030]
keywords: [Akita, branch extraction, paired blocks, short kernel vectors, Fiat–Shamir]
---

# Can we extract corresponding blocks without assuming correct responses?

Start with the ring equations satisfied by each accepting branch in [Akita Definition 10.30, Theorem 10.31, and Corollary 10.32](https://opencryptology.org/2026/1983/text). Responses are given independently for each branch. We do not assume that a single original table generated them in advance. Equality of commitment digits and partial evaluations across branches requires a separate binding argument.

From two branches differing in one paired coordinate, can we extract values that simultaneously satisfy the inner image equations of each table and the relation between the tables? Track denominators and shortness of the extracted values. Also investigate how often there is no other accepting branch when changing just one random value. Later randomness and messages need not match.

## Conditions obtained

[Extraction from branches](../Akita/Extraction.lean) takes a set of branches for which later checks have yielded exact ring equations. Assume N random coordinates with q choices each and invertible differences between distinct choices.

1. Accepting centers lacking a partner that differs in any one required coordinate account for at most N/q of all candidates. If more branches accept, at least one center supports comparisons in every coordinate.
2. Assume that the inner images of M and ZZ and the right-hand side of their relation are independent of the branch. If each branch passes all three checks, taking differences extracts an element for each block that satisfies both inner image equations and the relation simultaneously. Responses themselves may be arbitrary in each branch.
3. For an extracted value x, the quantity that directly inherits shortness is d x, where d is the challenge difference. When distinct extracted values x, y have the same inner image, clearing denominators yields a nonzero kernel vector e(d x) − d(e y). Bounds on the actions of e and d and on the two response differences determine its size.

N/q has a different meaning from the 1/q bound on cancellation of a fixed error. An overall soundness argument must also address binding B and D to obtain common images across branches, compression, extraction to recover later equations, concrete norms, and the transition to Fiat–Shamir.
