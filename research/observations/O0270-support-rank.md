---
id: O0270
from: [I0001, I0170, I0529, I0559, I0565, I0568, I0569, F0946, F3830, F3836, F3837, F3838, F3839, F3840, F3841, F3842, O0266, O0268, O0269, E04004, E04007, E04008, E04009, E04011, E04013]
keywords: [Qwen3-0.6B, sparse exact scores, minimum rank, triangular submatrix, endpoint tags, padded rows, input embedding]
---

# Factoring the tags saves raw rows but leaves all output table sizes unchanged

Reconstruct the exact [64 public histories](O0266-vocabulary-proof.md) at each of two coarse scales. Include every leader and every rescued outsider through the last prediction. Both arms cover the same 17,375 targets. Match all 128 output support digests in [O0268](O0268-star-opening.md).

Consider the fixed-support endpoint test in [I0569](../intents/I0569-support-rank.md). For each graph certify a lower bound by an ordered triangular submatrix and an upper bound by two explicit sparse integer factors. Check the nonzero pattern of their product modulo 2⁶⁴−59. The same identities hold over the quadratic extension. The table reports sums across requests, rounding each request separately to a power of two where indicated.

| Coarse scale | Independent stars | Lower | Upper | Exact cases | Padded stars | Padded lower and upper | Padded stars with input | Padded lower and upper with input |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 786432 | 11671 | 11506 | 11516 | 55/64 | 16896 | 16896 | 17024 | 16896 |
| 524288 | 9846 | 9682 | 9688 | 58/64 | 13824 | 13824 | 13952 | 13824 |

The remaining raw gap is at most two rows on any single graph. The two certificates determine the padded size separately on all 128 graphs. A degree-one elimination already contributes 11,342 and 9,566 rows to the respective lower bounds. Counting nonzero entries in the factors, the two totals fall from 179,892 to 179,467 and from 84,880 to 84,465. The cost of forming the combinations depends on the implementation.

In each request at least nine input IDs are absent from the output support. With an extra input column, choose a Boolean time point selecting one such live occurrence and a nonzero input tag. That unused ID can be the last row of the triangular witness. This adds one to the lower bound for a budget valid for every point. A separate input factor always suffices for the upper bound. The result concerns uniform capacity. An individual random column can have cancellations.

At 512 predictions, the two output patterns go from 241 to 236 and 206 to 204 rows. After adding one for the input both still need 256 slots. The only changes in padded capacity with the input are request 1191 at 786432 and request 765 at 524288. In each the original 128 output stars plus one input row needed 256 slots. The new 126 plus one fit in 128.

For a first integration the mixed stars with independent tags preserve the existing one-unit interactive test. The endpoint version can be reconsidered on different supports or without power-of-two padding. Its fixed discrepancy test costs up to two field units by [F3840](../Akita/SupportRank.lean). This lower bound is restricted to a fixed number of separated bilinear rows on freely variable endpoint sources. It does not bound all Akita protocols, actual elapsed time or the cost of a complete inference proof. [O0269](O0269-split-opening.md) measures a different implementation with explicit edge rows and no chronological input join.

[Method](../../bench/akita-opening-chain/research/support-rank/README.md), [per-request certificates and counts](../../bench/akita-opening-chain/results/support-rank/items.csv), [sums](../../bench/akita-opening-chain/results/support-rank/summary.csv) and [axiom audit](../../bench/akita-opening-chain/results/support-rank/axioms.log).
