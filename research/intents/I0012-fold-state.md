---
id: I0012
from: [I0004, I0010]
keywords: [Fold, state recovery, kernel inclusion, partial evaluation, table lifetime]
---

# When can we discard the original table before or after Fold?

Proposal 31. Find conditions for recovering a later read L(x) exactly from a fixed state S(x). For linear maps over a field, ker S ⊆ ker L is a candidate condition. Also investigate nonlinear recovery and restrictions on admissible inputs.

Does the required state differ before drawing randomness and after generating the response? Specify the partial evaluation, the inner image, the response, and which values can be recomputed. Examine [tables read by another segment](../../bench/akita-opening-chain/pcs-dependency-review.md#区間をまたぐ参照).
