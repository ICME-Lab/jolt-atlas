---
id: I0603
from: [I0599, I0600, I0602, I0107, I0202, I0207, I0218, I0222, F0307, F0311, F1520, F1521, F1522, F3912, F4008, F4033, O0305, E04258, E04259, E04260, E04261]
keywords: [adaptive attempts, classical random oracle, proof repetition, verifier completion, transcript binding, domain separation, prefix closure, independent projection, query budget]
---

# Can two distinct charged trials certify the same fixed request?

For a fixed false [strict claim](I0602-strict-chain.md), one possible improvement is two separate application transcripts after exactly the same public lead. Permit arbitrary interleaving of the adversary's queries, repeated prefixes, abandoned proofs and a single final verifier completion. Count all queries before either proof is chosen. The answer at each new logical challenge must satisfy its conditional error bound even given the prior charged events. A deterministic replay may use an earlier event only in the same lane. A domain-independent failure needs its own term.

## What would be sufficient?

A fresh draw can cover several independent coordinates, including subsequent calls with no intervening message, if the earlier prefix determines every relevant residual. Reckon prices per first owner of such a draw. Model the pre-query history by a partition. Require each past hit to be determined on every cell of that partition and require the new conditional error bound within every cell. Deduce a two-hit bound even when both predicates are chosen adaptively with the help of all earlier answers.

Track state collisions, guessed preimages, setup, binding, all native opening obligations and any reduction errors separately. One specific missing child suffices at a lead hash even with a fanout of 1024. Only an error admitting a distinct online charge in each lane can use the two-hit estimate. A bound on marginal acceptance for a single packet does not imply this condition.

## Projection choices

Replace the two channel restriction vectors and the time projection of the update by independent entries at the same algebraic interface. Keep the remaining multilinear evaluation points. Show that a wrong matrix or three-axis tensor vanishes on these independent rank-one projections with at most two or three field units respectively. Compare the highest entire uninterrupted move, the cost of a single completion and the effect of attack budget under both profiles. An illustrative budget of 2⁶⁴ classical queries is a sensitivity point, not an assumption imposed by the application.
