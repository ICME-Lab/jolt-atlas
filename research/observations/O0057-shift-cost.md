---
id: O0057
from: [I0202, I0203, F1333, F1341, F1342, F1343, F1348, F1351]
keywords: [H100, Jolt, proof of work, nonce search, security bits, local soundness, conditional loss, Fiat-Shamir]
---

# Two guarded comparisons become expensive above 120 local bits

The [public synthetic schedules](../../bench/akita-opening-chain/results/cuda-duplex/profiles.csv) use the full-height losses in I0202 at eight target rates. Each schedule has 32 samples on one H100 80GB HBM3. The joint path uses a pooled early response of six quadratic elements and a late pair of single draws. The split path has four work steps, including one for the quarter slots. The six independent fixtures at a sample index use distinct prefixes. Every step includes a further fixed message and draw as a continuation check. The GPU times are sums per sample followed by the median. No proof computation between steps or graph construction is included.

| Target per fresh attempt | Joint median | Joint p90 | Split median | Median additional joint bytes |
|---:|---:|---:|---:|---:|
| 100 | 40 μs | 48 μs | 79 μs | 0 |
| 112 | 65 μs | 71 μs | 129 μs | 4 |
| 116 | 166 μs | 258 μs | 296 μs | 6 |
| 120 | 1.754 ms | 2.406 ms | 2.757 ms | 6 |
| 124 | 26.552 ms | 46.119 ms | 38.758 ms | 8 |
| 128 | 365.195 ms | 553.280 ms | 659.905 ms | 9 |

The [stock reader](../../bench/akita-opening-chain/results/cuda-duplex/verification.csv) agreed with every work step and continuation. Through 12 work bits the host also ran the ordinary writer on 768 of the 1,536 samples. For the larger prices the host checked acceptance, canonical encoding and continuation. Minimality at those prices relies on the schedule argument and implementation, with a second GPU schedule on a subset. A changed nonce can itself be valid, so the 8,448 negative checks require rejection or a different continuation. The [search rates](../../bench/akita-opening-chain/results/cuda-duplex/search.csv) count useful trials up to the least hit. They exclude parallel work beyond that hit from the numerator.

This prices only the equality conditions covered by F1342 and F1343. Their assumptions, the earlier projection, application transitions, any extraction loss, commitment binding and cumulative adaptive queries remain separate. In particular the 128 row does not establish a 128-bit proof.
