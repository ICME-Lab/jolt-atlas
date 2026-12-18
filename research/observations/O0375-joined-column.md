---
id: O0375
from: [I0641, I0642, I0643, I0721, O0347, O0348, E05185, E05186, E05187, E05189]
keywords: [Qwen3-0.6B, H100, projected histogram, signed exterior, dictionary, weighted lookup, proof size, verifier time]
---

# The public column costs 34 milliseconds of verification on the long example

[Run 87](../../bench/akita-opening-chain/results/qwen3-joined/run87/summary.csv) holds the Q10 once24 registration and every decision fixed. A 24-token prompt and 1001 supplied greedy decisions give 1024 source positions. Every vector packet has a true stopping boundary and the same 1001 predictions. For each family take the median of seven warm H100 80 GB HBM3 runs in each order pooled together. Include the upload and return. Exclude registration, graph preparation and independent verification. Use the same rule with five warm samples per order on a three-worker local reader. These are individual-run medians on one lease.

| Family | Histogram | Gate exterior | Bytes | H100 ms | Predictions/s | Reader ms |
|---|---|---|---:|---:|---:|---:|
| s | Direct | Public | 526929 | 593.36 | 1687.0 | 207.17 |
| t | Tagged | Public | 526947 | 594.29 | 1684.4 | 176.15 |
| u | Projected | Public | 525994 | 593.79 | 1685.8 | 177.14 |
| v | Tagged | Signed | 465441 | 595.01 | 1682.3 | 171.90 |
| w | Projected | Signed | 464478 | 594.91 | 1682.6 | 173.18 |

In the direct comparison of s and w the reader lookup portion falls from 80.70 to 46.43 ms. The device lookup portion changes from 156.44 to 157.04 ms. Prepared vector replay reservations rise from 49209671680 to 49215963136 bytes. The [phase ledger](../../bench/akita-opening-chain/results/qwen3-joined/run87/reader-phases.csv) gives −61471 in the public prefix, −672 in lookup, +32 at the trace terminal for the extra plane and −340 in the particular native frames. The [forecast](O0348-exterior.md) counted only one field for a two-field trace terminal. With w the paired case is 784952 bytes in 1057.38 ms, with reader median 347.35 ms. Paired runs use four warm repeats in one block.

The [independent checks](../../bench/akita-opening-chain/results/qwen3-joined/run87/actions.csv) accepted 56 named packets and rejected 159 negative cases, including eight independently regenerated inconsistent witnesses. Strict checks distinguish computation of a mismatch from generation of the supplied response. All s controls reproduce the previous SHA-256 values. New families have limited cover capacity and require a padded height of at least 256. Unsupported heights and the malformed request fail on the author. A valid request after failure reproduces its prior output.

This is an empirical comparison. [The existing conditional work argument](O0312-work-factor.md) needs a new coverage check for a changed schedule. In particular the endpoint tags in t and v follow the fixed endpoint claims. In u and w the factors come from the bound histogram itself. The delayed check, tree challenges and late linear combinations still require their own terms. A signed exterior is a way to reduce disclosures with remaining tree capacity. It gives no privacy guarantee. See the [commands](../../bench/akita-opening-chain/research/qwen3-joined/README.md).
