---
id: O0411
from: [I0098, I0181, I0186, I0194, I0438, I0746, I0748, I0762, I0765, F5660, F5665, F5680, F5681, F5682, F5683, F5684, F5685, F5686, F5687, O0396, O0400, O0401, O0407, O0409, E05408, E05412, E05413, E05414]
keywords: [H100, causal attention, long context, scalar product, matching heads, count table, short cache, full rows, conditional proof, triangle]
---

# One product per causal site with a sixteen-group cut

The [paired author](../../bench/akita-opening-chain/research/qwen3-4b/paired.cu) in [run 122](../../bench/akita-opening-chain/results/qwen3-4b/run122/inputs.sha256) uses the same two alternating 1024-position inputs, 4096 mass units, extended rotations and all 36 layers as O0396. It keeps earlier keys across panels. At all four lengths the final IDs, sampled gaps and all first-panel layer states match run 106. It also checks the fingerprint of every original causal row against a new evaluation of the stored queries and keys. One [H100 80GB HBM3](../../bench/akita-opening-chain/results/qwen3-4b/run122/machine.json) ran the three schedules in the order shown. The long diagnostic is a single pass per length and schedule. The full, fixed 1024-position release is a separate experiment.

## Time and memory

A group holds h entire heads with hT≤65536. Its square has hT²/2 sites and its extra column hT/2. Each [trial](../../bench/akita-opening-chain/results/qwen3-4b/run122/causal.csv) uses the same oriented counts with at most 2³¹−1 sites per table. Direct proves the two scalar products separately. Forest proves the two upper trees over sixteen groups at a time and gives the two terminal checks a common query point. Cache stores the 17-bit gaps for those sixteen groups, saving a score regeneration. The initial count and score work is measured once and included in all three figures.

| T | Forward s | Direct s | Forest s | Cache s | Direct / forest / cache peak arena GiB |
|---:|---:|---:|---:|---:|---:|
| 1024 | 0.171 | 0.164 | 0.135 | 0.127 | 15.51 / 15.51 / 16.57 |
| 4096 | 0.727 | 1.513 | 1.607 | 1.500 | 21.38 / 21.38 / 25.63 |
| 8192 | 2.464 | 5.181 | 6.002 | 5.588 | 29.23 / 29.23 / 37.73 |
| 16384 | 9.039 | 20.964 | 24.575 | 22.710 | 32.76 / 32.76 / 41.26 |

The peak is the live arena watermark in the corresponding proof pass. It includes retained inputs. The fixed 50 GiB arena gives a total reservation of about 59.59 GiB including the model. Forward includes recording expensive reference data. The faster forward-only times of O0396 have a different boundary. The proof pass includes the score product, histogram, digest, priced query, lookup factors and all walks. It excludes the full-row statistics, reference powering, alternate score products for checking endpoints and independent reading. Timings use stream events, excluding graph capture, output transfer and file I/O. The excluded tests take another 1.388 s at 8192 for the cached run. These timings omit the rest of the inference proof.

At 8192 the direct product is 2.11 times as fast as the fraction reduction in O0400. O0401 takes 12.632 s for its cut and sends 953600 bytes. The cached product takes 5.588 s and sends 714864 bytes. The two reductions have different remaining obligations. In particular the I0762 scatter needs two address proofs, genuine count and label binding, the causal QK reduction and Akita openings. The dense term still grows quadratically. Doubling from 8192 to 16384 multiplies the cached reduction time by 4.06.

## Communication and independent checks

| T | Product groups | Count groups | Direct bytes | Either forest bytes | Reference bytes | Cached reader ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 18 | 1 | 245424 | 92464 | 624 | 0.561 |
| 4096 | 72 | 5 | 1101360 | 352448 | 2416 | 2.145 |
| 8192 | 144 | 21 | 2329392 | 714864 | 4976 | 4.306 |
| 16384 | 576 | 83 | 9050160 | 2820720 | 19792 | 18.411 |

These are conditional transcripts including the digest and nonce. The reader obtains one product per count group, two independently computed dense projections per product group and a final digest from the reference stream. It has no assurance that the reference or count commitment is genuine. The reader times have this limited scope. The more compact schedule also fixes the second query-rank issue of the direct control. Its forests can straddle count boundaries because their individual roots are explicit. At shorter lengths O0401 still sends fewer bytes.

The [original GPU streams](../../bench/akita-opening-chain/results/qwen3-4b/run122/conditional.tar) retain the original reference error. The proof table contains s·u for the reversed side while the original-row audit added s. The initial reader rejected the first square. With the explicit `unit-reference` option the [reader](../../bench/akita-opening-chain/research/qwen3-4b/paired_reader.rs) adds s(u−1) times the public strict triangle mass to the square reference and s(u−1) to the column reference. For row and column bits a,b from low to high that mass follows v←(1−a)b+((1−a)(1−b)+ab)v starting at zero. The high head factors sum to one. This correction is fixed by the two formulas, independent of the values being checked. No proof data change. The comparison accounts for all 4860 endpoints, including the extra column at every length. The opposite convention fails on every input.

The [independent checks](../../bench/akita-opening-chain/results/qwen3-4b/run122/paired-reader.log) verify all 12 transcripts and reject all 240 changes including cross-mode, convention, truncation and trailing-byte cases. Regenerated and cached files have the same [digests](../../bench/akita-opening-chain/results/qwen3-4b/run122/paired.sha256). The [small random prover](../../bench/akita-opening-chain/research/qwen3-4b/paired_tiny.py) separately tested the exact forest layout on 1, 2, 8, 15 and 16 groups. To replay the archived outputs use paired_reader.py with the application, scratch directory and locked Cargo artifact log. Run the resulting paired-reader on the extracted directory with `unit-reference`. This convention applies to the archived reference only.

## Whole-row support

The [full-row counts](../../bench/akita-opening-chain/results/qwen3-4b/run122/full-rows.csv) count each active current and predecessor label pair once per query and head. Binary chunks count the set bits of each such multiplicity. All 4695 active classes are distinguished. The active site counts including bottom triangles reproduce run 117.

| T | Active sites | Runs | Binary chunks | Runs per query-head |
|---:|---:|---:|---:|---:|
| 1024 | 176066608 | 28859579 | 39389872 | 24.46 |
| 4096 | 1096137117 | 124849764 | 174382935 | 26.46 |
| 8192 | 2748590571 | 258686414 | 366017627 | 27.41 |
| 16384 | 6528560081 | 535379722 | 763423989 | 28.37 |

The 8192 pooled count even including the bottom region is below the old 350493528 strict runs alone. The [group data](../../bench/akita-opening-chain/results/qwen3-4b/run122/rowcounts.csv) can price storage and padding more tightly than the last-query sample. Runs remain nearly linear in T on these four traces. Neither that profile nor the loss from a proposed label encoding is a property of arbitrary inputs.
