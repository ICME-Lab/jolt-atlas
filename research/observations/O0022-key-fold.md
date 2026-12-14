---
id: O0022
from: [I0158, F0773, F0775, F0779, F0781, F0783, O0020]
keywords: [causal attention, paired fractions, key projection, signed accumulation, quotient differences, operation counts, prover time]
---

# Most adjacent keys share the same row, but the two passes still read every short quotient

[The paired fraction experiment](O0020-paired-trees.md) introduced a second visit to implicit leaves during the first quadratic and a third for interpolation. [The new implementation](../../bench/akita-opening-chain/research/qwen-fold/qa_pairs.inc) keeps the first visit. It calculates the leading term from signed differences on the second visit, then interpolates projected values on the third. The [Lean results](../Akita/KeyFold.lean) give the equalities, exception bound and signed arithmetic conditions. They do not certify this implementation.

In [the pinned Q10 files](../../bench/akita-opening-chain/results/pushed/cost.csv) at padded height 1,024, each of 14 layer pairs has 16 heads with 512 rows of 512 column pairs. The p1001 prefix has 199,708 exceptions out of 58,720,256 pairs. A row can cross the query boundary once and contain a moved winner from each layer. A repeated location is counted once. This includes padded positions at shorter heights. On p54 there were 11,752 exceptions out of 229,376 pairs.

For p1001 the two changed passes evaluated 351,123,288 fewer numerators. They use 121,819,528 extension products in place of 939,986,404 including the tables and row products in [this count](../../bench/akita-opening-chain/research/causal/README.md#accounting-for-both-passes). The new regular path also uses 234,082,192 base products, 351,123,288 wide integer products, 58,520,548 short-difference products and 1,376,256 signed reductions. Both variants request 939,524,096 quotient bytes in those passes. Each projection table occupies 262,144 bytes at a time. Including the equality and packed weight vectors gives 409,600 bytes for the leading term. The first folded output and higher levels still exist.

The [before and after processes](../../bench/akita-opening-chain/results/pushed/paired.csv) ran once each per request on the same M3 Pro with four Rayon workers and Metal support for other parts of the prover. The fraction code runs on the host. For each of eight requests, all 16 public files matched byte for byte. The request, bits, anchors and common catalogs also agree with the corresponding earlier runs in [the cross-stage comparison](../../bench/akita-opening-chain/results/pushed/tradeoff.csv). These rows include different decoding modes. The pmax cover still supplies embeddings.

| Case | Fraction before (s) | Fraction after (s) | Whole process before (s) | Whole process after (s) | New verifier (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| wiki00 | 6.310 | 5.457 | 77.22 | 77.56 | 0.47 |
| p1001 | 6.367 | 5.352 | 84.97 | 83.70 | 0.53 |
| wiki23 | 6.127 | 5.268 | 75.00 | 78.19 | 0.48 |
| p1024 | 6.081 | 5.288 | 74.40 | 77.71 | 0.48 |
| pmax | 6.439 | 5.354 | 80.76 | 81.33 | 0.58 |

The fraction phase was shorter on all eight inputs. Four of the five processes at height 1,024 took longer overall. Neither a throughput improvement nor a peak saving on dedicated hardware follows from these runs. Even removing the entire new fraction phase would account for only 6.4% of the p1001 wall time at fixed costs elsewhere. The [final attention read reduction](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) still took 11.71–11.81 s across these five processes, after the separate range and gap work. Its quotient planes each contribute to just two linear reads before individual evaluations are needed for Akita.
