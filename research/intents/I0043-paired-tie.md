---
id: I0043
from: [I0009, I0011, I0023, I0030, I0041, F0005, F0008, F0017, F0018]
keywords: [TIE, paired challenges, Fold responses, subring linearity, FlashProve]
---

# Can we align the rows of M and ZZ to check TIE on Fold responses?

Keep the [existing order](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L1157-L1165). Fix M and U3, draw Θ, then fix ZZ and BZ. Let F(M) mix the columns of M with Θ in each row, and let G(ZZ) be the linear part of reconstructing that row from the high and low digits of ZZ. Incorporate the offset and invalid boundary digits into a public value k. The target is the equality F(M) + k = G(ZZ) across all rows.

Multiply each pair of corresponding row blocks by one sparse challenge, keeping separate responses for the original commitments. If F and G are linear over the subring, can we check this equation directly from the two responses? When two segments read the same M, can they share its response after fixing both ZZ tables?

Definition 10.30 of the [Akita paper](https://opencryptology.org/2026/1983/text) varies each coordinate of each group separately. Treating a pair as one coordinate requires revisiting extraction, simultaneous norm checks, error probability, and the verifier's coefficient evaluations. Compare against a proposal using independent randomness and the same bound partial values. Retain READ, lookup, and binding of the original tables.
