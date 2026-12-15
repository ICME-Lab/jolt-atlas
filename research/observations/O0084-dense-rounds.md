---
id: O0084
from: [I0232, O0081, O0082, O0083, F1564, F1568, F1576, E01946, E01950, E01951]
keywords: [Maverick, H100, signed weight, model projection, sparse Fold, quadratic sumcheck, working set, common point]
---

# Two synthetic scans and twenty common rounds fit in 44.42 GB

The [shape map](../../bench/akita-opening-chain/results/single-root/pieces.csv) assigns 399,676,866,560 coefficients to 373 polynomials of length 2³⁰. It covers the 433 non-embedding tensors. Of the 400,505,700,352 physical entries, 0.207% are padding. The [worker](../../bench/akita-opening-chain/research/single-root/README.md) generated signed integers in [−4095,4095] on device. These are deterministic and can be related by permutations. Each local input was a scaled equality vector with an independently computable evaluation.

One H100 80 GB HBM3 ran three [complete trials](../../bench/akita-opening-chain/results/single-root/h100/times.csv). The control matched every byte of the first polynomial's row projection, packed partials, terminal value and 33,554,432 signed response coefficients against the [host reference](../../bench/akita-opening-chain/results/single-root/control.log).

| Timed operation | Median seconds |
|---|---:|
| First generation | 0.9428 |
| Row projection | 0.4198 |
| Mix families and generate local inputs | 0.0288 |
| Initial products | 0.0136 |
| Quadratic messages | 0.0453 |
| Column folds and partial extraction | 0.0273 |
| Second generation | 0.9425 |
| Signed response | 1.9095 |
| Elapsed with host coordination and partial readback | 4.4663 |

The 373 individual, 52 mixed and 1,248 dense local projections take 28,068,282,368 bytes. The other fold buffer has half the extent. The device also held the 2 GiB source window and 128 MiB response. Peak PyTorch allocations and reservations were 44,413,601,792 and 44,432,359,424 bytes. Process peak RSS reached 1,097,793,536 bytes. The three 24,444,928-byte partial arrays differed. The same diagnostic shifts yielded the same response with extrema −8,678,747 and 7,796,303. Per trial, independent reconstructions checked one column of every polynomial, all 373 partial-to-terminal reads, all mixed and client values and 49 complete response sums. Local replay of the saved messages accepted 72 slots and rejected 288 changes to claims, peer digests, local messages or model reads.

The [native workload](../../bench/akita-opening-chain/results/omega/unseen/metrics.json) averaged about 172.48 seconds per 24 requests after startup. Here 4.47 seconds covers the synthetic arithmetic only. It omits the compressed source transfer and conversion, real local traces, PCS registration, challenge generation by Akita, recursive proof, final response download and verification. Different live intervals may overlap. The arithmetic result motivates measuring a full authenticated opening before optimizing the twenty rounds further.
