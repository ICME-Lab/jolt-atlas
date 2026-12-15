---
id: O0106
from: [I0259, I0260, O0105, F1677, F1678, F1679, F1680, F1681, F1682, F1683, F1684, E02119, E02122, E02124, E02126, E02128, E02129, E02131]
keywords: [Maverick, delayed opening, residual chain, embedding, token lookup, repeated token, final normalization, H100, Akita]
---

# Live checks of the state chain and both ends

The [delayed driver](../../bench/akita-opening-chain/research/state-link/README.md) covered the same 24 Maverick requests of 1,024 tokens each as [O0105](O0105-router-ranges.md). This test adds a signed commitment and 18 rounds over the untied embedding vocabulary. Each layer's 237-polynomial trace now contains its complete incoming state. Both adjacent commitments precede their common projection, which is included in the two local reductions. Keep the preceding signed source through registration of its successor. The last outgoing projection uses a disclosed row at position 1,023. Bind this row before the head query.

## Endpoints and controls

The [registration](../../bench/akita-opening-chain/results/state-link/all/h100/embedding.json) checked 1,034,485,760 signed integers and all inactive rows by decoding the packed source, comparing with the restored matrix and hashing the real entries. The hash matches the pinned tensor digest of the previous source calibration. A client supplies an authenticated [embedding receipt](../../bench/akita-opening-chain/results/state-link/embedding-pin.txt). The pin binds this specific catalog and integer digest to the Akita registration. This is a trusted registration step. An unknown prover presenting its own pin could substitute a different matrix.

The [independent audit](../../bench/akita-opening-chain/results/state-link/all/verify.log) matched all 24 embedding evaluations, 1,128 internal links, 24 final projected rows and their exact 78-bit energy and integer normalization checks. It matched all predictions and the expert digest, 2,304 comparison products, 7,824 local projections, 49 signed-source statements and the registered matrix opening. The initial CPU audit used the same variable for a sumcheck message and the last row. After the reader fix, the original archive passed. Two recipients verified without any peer requests or externally trusted projections. Each rejected 28 new mutations including a false value shared between two layers, swapped registrations, changed tokens, modified embedding proof and a different last row with identical normalized values. They also rejected 7 router changes, 5 decision changes, 14 table changes and 282 trace changes.

The [sparse test](../../bench/akita-opening-chain/results/state-link/swapped.log) checked two registrations queued before either opening, including proof-only and registration-only swaps. Separate [host controls](../../bench/akita-opening-chain/results/state-link/control.log) checked repeated token contributions, signed boundaries, padding, independently computed normalizations and altered increments or state digits.

## Communication

| Receiver bytes | Slots 0–15 | Slots 16–23 |
|---|---:|---:|
| Model and local messages | 979,308 | 928,108 |
| 48 signed trace messages with proofs | 4,334,653 | 4,279,357 |
| Table proofs | 440,832 | 440,832 |
| Checked side values and head score | 5,224 | 5,224 |
| Expert scores | 49,152 | 49,152 |
| Shared state values | 768 | 768 |
| Last row | 40,960 | 40,960 |
| Embedding messages with proof | 82,887 | 82,279 |
| Total | 5,933,784 | 5,826,680 |
| Increase over O0105 | 153,428 | 152,820 |

The client supplies its 4,096-byte token list. The 768 bytes of public request digests, the model and embedding pins, expected token and verifier catalogs are separate inputs. The 48 trace proofs totaled 3,611,773 bytes, the embedding proof 75,219 bytes and the matrix proof 78,712 bytes. All responses succeeded on their first attempt.

## Performance

The stopped H100 was available again. The [read](../../bench/akita-opening-chain/results/state-link/all/h100/volume.json) delivered 232.135 GB in 39.015 s at 5.950 GB/s. Preparation took 42.844 s including the read, followed by 6.294 s of registration replay. The [capture](../../bench/akita-opening-chain/results/state-link/all/h100/trace.json) used 13 host threads. GPU allocation reached 76.983 GB, reservation 82.903 GB and host cgroup use 245.294 GB. Two signed sources occupy 15.905 GB together. The extra buffer did not increase the overall maximum by that full amount. Occurrence processing used smaller groups of six, four and three slots.

| Seconds | O0105 | Linked |
|---|---:|---:|
| Embedding registration and validation | — | 4.832 |
| Embedding reductions and opening | — | 1.821 |
| Computing and checking boundary values | — | 0.478 |
| Exposed trace work, excluding the boundary timer | 66.447 | 73.342 |
| Replay through last trace | 192.674 | 214.063 |
| Model opening | 35.192 | 45.702 |
| Online including embedding registration | 228.081 | 259.892 |
| Entire worker through local checks | 316.093 | 346.012 |

These intervals overlap or nest. Of the embedding setup, 4.493 s were spent checking the packed table and digest. Subtracting all 4.832 s gives 255.060 s, an accounting estimate assuming that setup is already paid and the signed source is available. It is not a separate replay. The [trace measurements](../../bench/akita-opening-chain/results/state-link/all/h100/sealed.json) include 68.765 s of overlap and 19.715 s waiting. Variation in the matrix opening accounts for 10.510 s of the 31.811 s difference between these two individual online intervals.

## Limits

The link tests constrain an incoming state and the preceding outgoing sum in the field. Integer lifting also needs range evidence. Internal normalization, the attention and feed-forward operands, individual rounding and activation equations and full security still need work. The disclosed last row makes this unsuitable as a privacy claim.
