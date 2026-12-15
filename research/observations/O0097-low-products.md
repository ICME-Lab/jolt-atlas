---
id: O0097
from: [I0251, I0248, O0095, O0096, E02056, E02058, E02059, E02060]
keywords: [Maverick, grand product, occurrence, low word, GKR, two probes, public histogram, timing, H100]
---

# Two occurrence products end at one normalized read in each of 1,152 cases

The [driver](../../bench/akita-opening-chain/results/low-products/h100/driver.log) replayed the first 24 public requests of length 1,024 on one H100 80 GB. The 24 predicted tokens and the digest of 589,824 selected expert indices agreed with [O0095](O0095-row-sum.md). Each layer supplied one [public histogram per request](../../bench/akita-opening-chain/research/low-products/README.md). Each comparison bound the source, pairing, input set, layer, slot and count digest. The paired tree contained 59,265,515,520 real low words plus 18,043,895,808 dummy positions. Both original products agreed with the counts in all cases. After eliminating the copy axis and deferring the change of scale, a separate scan of the keys matched all 1,152 terminal reads.

## Observed times

The [volume](../../bench/akita-opening-chain/results/low-products/h100/volume.json) supplied 232,134,674,688 bytes in 40.962 s at 5.667 GB/s. Hashing and host reordering overlapped that read. Source preparation including verification took 44.298 s. The new worker reached Python 97 s after the controller began provisioning, including the container image pull. The [Python worker](../../bench/akita-opening-chain/results/low-products/h100/completed.json) took 140.41 s including setup, source preparation and transfer controls. Retrieval and shutdown are outside that interval.

| Measured part | Seconds |
|---|---:|
| Inference phases including key initialization and capture | 62.811 |
| Histograms, hashes, public samples and initial poles | 2.520 |
| Two table products per histogram | 0.070 |
| Build upper levels and check both products | 4.328 |
| Upper descent | 12.999 |
| Last level including correction | 4.398 |
| Independent contraction on the worker | 4.873 |
| Save proof data | 0.017 |
| All [occurrence work after capture](../../bench/akita-opening-chain/results/low-products/h100/products.json) | 29.206 |
| Overall including interphase cleanup and instrumentation | 92.897 |

The phase totals include synchronization, host checks and transcript handling in the intervals that ran them. The measurement is one run. Peak allocated and reserved GPU bytes were 60,828,452,352 and 65,563,262,976. Sampled peak cgroup memory reached 240,135,766,016 bytes. The 51,539,607,552-byte upper-level allocation coexisted with the integer keys after each layer released its matrices. Retaining another 20,937,965,568 bytes of input projections plus raw outputs at the same time would need a different schedule.

## Independent checks and limits

The [host fixture](../../bench/akita-opening-chain/results/low-products/host.log) checked 408 signed shift sites and 48 small descents. The [CPU reader](../../bench/akita-opening-chain/results/low-products/h100-verify.log) replayed all 1,152 transcripts against the recorded digest, pair of roots and trusted terminal. For layer 0 slot 0 and layer 1 slot 23 it independently checked the public counts, reproduced both products and rejected 38 changes across the two cases. [Separate invocations](../../bench/akita-opening-chain/results/low-products/standalone.log) used one slot at a time. The other 1,150 histograms were checked only on the device worker.

Per request the 48 proofs occupy 579,072 bytes. Their current public counts occupy 25,165,824 bytes and the trusted endpoints occupy 768 bytes. An archive with just two count files does not lower this public cost. A later verifier must authenticate these normalized reads and the underlying trace. The run assumes the source is fixed before the poles. It supplies neither a full inference proof nor an end-to-end security estimate. The model proof of O0095 used different, earlier points. A sum of those two timings would double-count inference and omit the reduction connecting them.
