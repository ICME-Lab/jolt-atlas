---
id: O0103
from: [I0256, O0102, F1658, F1659, F1660, F1661, F1662, F1663, E02094, E02095, E02100, E02102]
keywords: [binary counts, Maverick, H100, histogram, multiplicities, table descent, lookup argument, per-client traffic, Akita]
---

# Committed counts removed 24,718,012 bytes per client

The [worker](../../bench/akita-opening-chain/research/binary-trace/README.md) packed four additional bit planes per request in each of the 48 existing trace commitments. It repeated the same 24 Maverick requests and the one-opening overlap of [O0102](O0102-overlap-trace.md). Both comparisons used the public model pin, the slot and layer and the commitment before their challenges. The original count digest was retained for the experiment audit only. Recomputing the histogram during each occurrence proof checked the precommit data against all 59,265,515,520 active sites.

## What was checked

The [returned-data checks](../../bench/akita-opening-chain/results/binary-trace/all/verify.log) matched all 1,152 previous histogram digests, active counts, predicted tokens, dispatch digest and model registration. They matched all 2,304 weighted products against the occurrence roots. For two example histograms a second CPU calculation evaluated both products directly. Each slot recovered the same 48 trace and one model statements, including all 1,248 projected model inputs. The reader verified the 48 Akita proofs and the two example clients separately verified the full transcripts.

The individual client commands receive no count histogram, claimed occurrence roots or count digest. The 64 plane roots per slot and layer imply both occurrence roots. At each of the two path lengths the checker rejected 14 table mutations and 147 trace mutations, along with the PCS controls. One mutation multiplied the first root by four and divided the next by two, preserving the weighted product. The subsequent table check rejected it. [Independent controls](../../bench/akita-opening-chain/results/binary-trace/count.log) also exercised a zero pole, 32-bit carries, direct non-Boolean moments, a count swap and mass-preserving non-bits.

## Costs

| Per-client bytes | Slots 0–15 | Slots 16–23 |
|---|---:|---:|
| Model and local messages | 979,490 | 928,290 |
| Trace packets including the 48 Akita proofs | 4,282,884 | 4,227,588 |
| All 48 table proofs | 440,832 | 440,832 |
| Other side data including 32 trusted bytes | 5,216 | 5,216 |
| Total | 5,708,422 | 5,601,926 |
| Prior total including public counts | 30,426,434 | 30,319,938 |

This includes the changed Akita proof lengths, terminal vectors and 48 sets of 64 roots. Traffic declined by 81.24% or 81.52%. The table transcript alone costs 9,184 bytes per layer, versus 524,288 public count bytes.

| Measurement | O0102 | With count proofs |
|---|---:|---:|
| Exposed trace work, s | 43.227 | 63.205 |
| Replay through common reduction, s | 166.415 | 191.317 |
| Model opening, s | 39.747 | 39.155 |
| Online through proof receipt, s | 206.274 | 230.677 |
| Worker including local controls, s | 293.168 | 317.166 |
| Peak allocated, GB | 76.384 | 76.598 |
| Peak reserved, GB | 81.942 | 83.754 |
| Highest sampled cgroup counter, GB | 245.177 | 245.177 |

On the resumed 251 GB H100 worker with 13 CPU threads the [read](../../bench/akita-opening-chain/results/binary-trace/all/h100/volume.json) took 38.478 s at 6.033 GB/s. Source preparation took 42.478 s including the read. Restoring the checked registration added 6.404 s. [Histogram preparation and the new tree](../../bench/akita-opening-chain/results/binary-trace/all/h100/sealed.json) consumed 1.426 s and 5.165 s respectively. Other intervals also moved. A single pair of measurements cannot isolate causality for the whole 24.40 s increase. The local CPU packet reconstruction and checks through shared statements took 30.35 s for all 24 slots, excluding the separate PCS calls. This timing depends on the interpreter and local load.

The remaining two trusted head values have the same role as in O0100. The result checks consistency with the committed sources and does not cover their entire integer semantics, the link to a final token, privacy or security of the full transcript.
