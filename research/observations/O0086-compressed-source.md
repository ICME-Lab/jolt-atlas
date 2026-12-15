---
id: O0086
from: [I0234, I0235, O0082, F1585, E01971, E01975, E01980, E01987, E01988]
keywords: [Maverick, GGUF, quantization, compressed model, host memory, slab order, H100, checksum]
---

# One compressed copy reproduces the public integer weights

On a Secure H100 with a 250,999,996,416-byte host cgroup and a 13.6-core quota, the [worker](../../bench/akita-opening-chain/research/maverick-products/README.md) verified all five pinned raw shards. Each receiver hashed the original bytes in order. Once a tensor's extent and its normalization data were available, the worker permuted its compressed blocks in the same extent. It restored the integer weights in natural order and selected one exponent for each product tensor. The embedding used the specified fixed exponent.

The [canonical file](../../bench/akita-opening-chain/results/maverick-products/calibration/wsums.txt) contains sizes, exponents, widths and SHA-256 digests of all 434 integer tensors. Its SHA-256 is `689cd1d0e84e6c6059cd1c4056c8532a436d88f7fa3803d835d2964be33eb519`, the same as the [earlier natural-order reconstruction](O0082-maverick-routes.md). The [local replay](../../bench/akita-opening-chain/results/maverick-products/calibration/check.log) also checked the 433 non-embedding shapes against the layout. The source identity used for the diagnostic includes these checksums, the index, policy, KL and piece map. This verifies agreement of the measured computations. It does not prove the provenance of a future registration to a client.

| Quantity | Measured or counted value |
|---|---:|
| Raw bytes including metadata | 232,134,674,688 |
| Compressed product weights | 231,537,697,280 |
| Contiguous runs for a complete W13 scan | 1,069 |
| Peak sampled host cgroup, including shared pages | 235,242,741,760 B |
| Peak allocated / reserved by PyTorch during preparation | 50,510,198,784 / 74,547,462,144 B |
| Network, permutation, conversion, digest and bookkeeping | 1,009.322 s |
| First 320 registration transforms including source reads | 73.514 s |

The [preparation](../../bench/akita-opening-chain/results/maverick-products/calibration/source-audit.json) overlapped the receivers, integer conversion and digest checks. The [per-tensor times](../../bench/akita-opening-chain/results/maverick-products/calibration/conversion.csv) sum to 119.565 s and exclude queued digest work. They are inside the preparation interval. Host samples at 50 ms can miss short peaks. Shared memory pages are visible to several processes and their RSS values cannot be added.

The first 320 polynomials account for 197,165,842,432 compressed bytes. The [last transform interval](../../bench/akita-opening-chain/results/maverick-products/calibration/driver.log) therefore averaged 2.68 GB/s including reconstruction and the two registration transforms. Collection ended before the complete registration. This run supplies no model commitment, inference, online proof or verification time. The [earlier placements](../../bench/akita-opening-chain/results/maverick-products/attempts.json) establish neither a general host capacity nor a network speed. The compressed source itself would not fit entirely in the first placement's 188 GB cgroup.
