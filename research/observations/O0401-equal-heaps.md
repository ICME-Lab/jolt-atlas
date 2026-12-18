---
id: O0401
from: [I0748, F1159, F4365, F5563, O0400, E05321]
keywords: [equal heap, regenerated cells, cut boundary, signed slots, batched prefix, conditional GKR]
---

# Reusing one heap cuts the tree packet near half at 8192

[Run 112](../../bench/akita-opening-chain/results/qwen3-4b/run112/causal.csv) repeats the 36-layer, 4096-mass, single H100 experiment of [O0400](O0400-causal-replay.md). One measurement per length. Use the same teacher-forced history and space blocks, all earlier keys and the same full vocabulary. The leader and gap fingerprints and the 144 first-block layer comparisons match run 106. These times exclude graph construction, the separate reference checks, file I/O, the reader and all other proof obligations.

| Positions | Cut bits | Reduction s | Extra score pass s | Cell build s | Live arena GiB | Bytes before | Bytes now | Reference reader ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 4 | .260 | .008 | .059 | 19.15 | 112400 | 48208 | .898 |
| 4096 | 6 | 3.483 | .106 | .704 | 35.51 | 494112 | 204048 | 3.391 |
| 8192 | 8 | 12.632 | .414 | 1.532 | 37.28 | 1951568 | 953600 | 9.505 |
| 16384 | 10 | 49.679 | 1.832 | 4.816 | 41.33 | 7779168 | 4484112 | 28.723 |

The [device implementation](../../bench/akita-opening-chain/research/qwen3-4b/cut_proof.cuh) uses one paired heap of 4 GiB at 1024 and 16 GiB at the other lengths. The full device reservation remains near 59.59 GiB including the fixed 50 GiB arena. At 8192 the shifted count and aggregate table consumes 128 MiB. Its direct test requires .198 ms. The upper tree costs 49.85 ms and the lower trees with the diagonal 7371 ms. The replay adds 15.4% reduction time while saving 51.1% in tree traffic on this input. The two experiments also differ in table layout and mask derivation.

The [reader](../../bench/akita-opening-chain/research/qwen3-4b/cut_reader.rs) takes the upper packet, interpolates each of the four incoming fields for the real groups, accounts for empty indices and checks both components before accepting the result. It checks the sum and every terminal against the reference sidecar. All [72 negative cases](../../bench/akita-opening-chain/results/qwen3-4b/run112/reader.log) failed, including four separate edits at the first local boundary per length. The tests log rejection, without attributing each rejection to one check.

At 16384 the direct reference prefix comparison takes 104 ms against 19038 ms in run 111. Each group now saves its point. One kernel processes all 1152 heads using those points. This speedup applies to a diagnostic that would have to be replaced by an authenticated relation. Digest and endpoint reference trust, upstream weights, openings and the rest of the long proof remain open as in O0400. The 1024 row uses the diagnostic layout too. Its timing cannot be added to the complete 1024-position application.
