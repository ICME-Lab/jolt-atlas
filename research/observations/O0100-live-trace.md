---
id: O0100
from: [I0254, O0099, F1649, F1650, F1651, F1652, F1653, F1654, F1655, F1656, F1657, E02086, E02092, E02093]
keywords: [Maverick, H100, Akita, shared opening, live trace, projection, single recipient, high correction, early inputs]
---

# All 48 live trace openings fit alongside the model proof on one H100

For the 24 fixed requests with 1,024 positions apiece, the [producer](../../bench/akita-opening-chain/research/live-trace/README.md) committed the intermediate data of each layer jointly across slots before its first low-word challenge. In each layer the client checked its high correction and four to seven projected inputs against that source. The 48 groups each used 194 signed polynomials with 24 variables. The model still used one registered weight commitment and one online opening. The full trace contained 59,265,515,520 active low-word sites across the batch.

## Verification

The first [control](../../bench/akita-opening-chain/results/live-trace/three/verify.log) included layers 0, 1 and 3, representing a dense layer and the two routed rotation choices. In the [full replay](../../bench/akita-opening-chain/results/live-trace/all/verify.log) all 1,152 original histogram digests, 24 predictions, selected expert digest and original model pin matched. Each of the 24 slot readers recovered the same 48 trace statements and shared model statement using its own messages, authentication paths and shared parts. The 1,248 late input projections matched the independent model reader.

The independent Akita checker accepted all trace proofs. Slots 0 and 23 separately verified the model and all traces, each rejecting 126 changes to the trace inputs or packets, a changed public histogram and the Akita negative controls. The local archive retains one full public histogram per example. The remaining counts were checked during production and their boundaries supplied to the reader. The data needed to replace these boundaries are charged at their full size.

## Measurement

The [source](../../bench/akita-opening-chain/results/live-trace/all/h100/volume.json) came from the retained 300 GB volume. The 232,134,674,688 bytes took 39.066 s to read with 12 reader threads, or 5.942 GB/s including any cache effects. The 434 entry audit overlapping this read ended at 42.969 s. Restoring the checked registration cost 6.676 s. The full experiment resumed the control Pod with 251 GB host limit and 13 prover threads. The hardware and contention of O0099 differed. These are individual runs.

| Measurement | O0099 | Three layers | All 48 |
|---|---:|---:|---:|
| Online through model proof receipt, s | 154.934 | 167.932 | 260.325 |
| Whole worker including local checks, s | 235.518 | 257.624 | 348.468 |
| Peak allocated, GB | 69.472 | 76.384 | 76.384 |
| Peak reserved, GB | 77.790 | 83.418 | 81.137 |
| Highest sampled cgroup counter, GB | 245.098 | 245.933 | 245.170 |
| Trace proofs alone, bytes | 0 | 225,641 | 3,612,303 |
| Trusted projection data with public counts, bytes | 5,216 | 4,880 | 32 |

Of the 97.527 s of measured [trace work](../../bench/akita-opening-chain/results/live-trace/all/h100/sealed.json), 12.169 s prepared and committed the sources, 11.815 s constructed and reduced the local and packed equations and 73.543 s produced the openings. No trace needed a second signed response. The replay including the head and common reduction took 220.760 s. A single model response scan sufficed. Including its initial projection and Akita proof, the final model opening took 39.458 s.

| Recipient bytes | Slots 0–15 | Slots 16–23 |
|---|---:|---:|
| Prior protocol messages including the 78,751-byte model proof | 979,347 | 928,147 |
| Trace packets including the 48 proofs | 4,276,047 | 4,220,751 |
| High and input claims and two trusted head values | 5,216 | 5,216 |
| Public histograms | 25,165,824 | 25,165,824 |
| Total | 30,426,434 | 30,319,938 |

## Scope

For the 48 blocks this authenticates 7,776 projections as evaluations of the stated combinations of committed values. The two remaining trusted values per client are the final head claim and its input evaluation. Binding reads does not ensure a correct integer computation. Further checks include the embedding, inter-layer state, decompositions, ranges, clamp, normalization, attention and other nonlinear operations, expert selection and the decision rule. The timings exclude setup and independent client verification from the online interval. No full-protocol security, privacy guarantee or equivalent end-to-end comparison follows.
