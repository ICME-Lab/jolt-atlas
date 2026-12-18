---
id: O0400
from: [I0098, I0181, I0209, I0746, F1439, F5553, O0396, O0398, E05313, E05317]
keywords: [causal fractions, long context, H100, regenerated scores, conditional proof, Qwen3-4B]
---

# Reconstructing scores permits a 16384-position causal reduction on one H100

[Run 111](../../bench/akita-opening-chain/results/qwen3-4b/run111/causal.csv) measures one run per length with 4096 mass units and the teacher-forced history and space panels of [O0396](O0396-filtered-shift.md). The 36 layers use the same continuous prefix at each length. The [forward](../../bench/akita-opening-chain/research/qwen3-4b/causal.cu) time includes projection retention and per-row integer fingerprints. Final leader and gap sample digests and the first panel's 144 layer-state comparisons all agree with run 106. No long-response generation or overall proof is measured.

| Positions | Instrumented forward s | Causal reduction s | Of which paired trees s | Separate audit s | Peak live arena GiB | Tree bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | .173 | .212 | .158 | .022 | 19.11 | 112400 |
| 4096 | .722 | 2.771 | 1.954 | .332 | 35.45 | 494112 |
| 8192 | 2.465 | 10.949 | 7.744 | 2.488 | 37.15 | 1951568 |
| 16384 | 9.031 | 44.132 | 31.020 | 19.474 | 40.83 | 7779168 |

The arena is reserved at 50 GiB, with about 59.59 GiB of total device use at all lengths. Live arena includes the inherited 1024-slot diagnostic trace and vocabulary staging. Separate measurements cannot simply be added to a complete 1024-slot proof. At 4096, 8192 and 16384 the measured serial reduction alone allows at most 1478, 748 and 371 executed positions per second respectively. This is an accounting limit for this implementation. Predictions in one request cannot exceed its executed positions.

## Exactly what is checked

The [stage](../../bench/akita-opening-chain/research/qwen3-4b/slab_proof.cuh) uses true rotated queries, the grouped keys, observed integer row shifts and projected values. It uses fixed diagnostic affine coefficients and one common aggregate table with local counts. It builds two score passes and a replayable CUDA graph per tree shape. It forms the global table, hashes the tables, performs one guarded pole draw, draws independent slab offsets, proves all the rectangle trees and one extra diagonal tree, and writes every reduction field on the device. Times are CUDA event intervals, excluding graph construction, reference checks, transfer to files and reader time. At 8192 the two score passes take 412 and 412 ms, while filling the tables takes 2376 ms.

Compare the reconstructed scores by deterministic per-row fingerprints. These are diagnostics with possible collisions. The uncompressed [reference](../../bench/akita-opening-chain/research/qwen3-4b/causal_check.py) also checks the summed rational value and computes each final pair by a separately implemented direct prefix contraction from the original vectors. The [Rust reader](../../bench/akita-opening-chain/research/qwen3-4b/slab_reader.rs) replays the challenge chain and all fraction reductions and checks these externally supplied reference values. It rejects [14 altered cases at each length](../../bench/akita-opening-chain/results/qwen3-4b/run111/reader.log). The references cost 368, 1232, 4688 and 18512 bytes respectively. The large 16384 audit cost is dominated by a serial prefix in a few blocks at a time.

The reader is conditional on those reference values and on the starting digest. No Akita openings of the long trace or histogram, authenticated label total, correct upstream random weights or full inference claim are included. The packet exhibits the wire cost of independent paired trees. It is not a standalone SNARK. The size and timing of a shared cut remain open.
