---
id: O0269
from: [I0001, I0099, I0114, I0238, I0265, I0559, I0565, I0566, I0567, F3823, F3824, F3825, F3826, F3827, F3828, F3829, O0266, O0267, E03996, E03998, E03999, E04000, E04005, E04006]
keywords: [H100, CUDA, Akita, Qwen3-0.6B, coefficient packing, signed response, radix 128, sparse Fold, shared contraction, native opening]
---

# The retained split and a two-digit Fold nearly halve the cost of the public readout

Use the same [registered Q10 vocabulary and 24 queries](O0267-cuda-readout.md) and [one H100](../../bench/akita-opening-chain/results/split-opening/machine.json). Keep four Rayon threads, all reductions, the catalog, the recursive CPU backend and the reader. Compare the original root (0), reuse both halves for packing (1), then also process the signed rotations on CUDA (2). Run all three on direct and dyadic at 112 and 512 targets. Rotate the order three times per case. Run setting 2 for the entire set of queries.

The [local control](../../bench/akita-opening-chain/results/split-opening/local.csv) and both [device controls](../../bench/akita-opening-chain/results/split-opening/audit.csv) recomputed the original arrays and checked elementwise equality. The native schedule supplied three packing bits, 298 blocks of 512 positions, two radix-128 digits and challenge mass 31 per block. All 98 pairs reproduced the entire original packet by SHA-256 and passed verification and decision replay. Each used one packing and one sparse call. The [transferred dyadic packet](../../bench/akita-opening-chain/results/split-opening/receipt.csv) also passed the independent original reader on the Mac. H is still public. The four histories retain their previous 1, 0, 4 and 3 disagreements with the supplied targets.

Medians of three warm author intervals in seconds. Speedup is the median of paired ratios of setting 0 to setting 2. Last column subtracts the two measured source operations within each setting 2 opening.

| Targets and method | Original | Retained | Both | Speedup | Remaining opening |
|---|---:|---:|---:|---:|---:|
| 112 direct | 3.512 | 2.752 | 1.707 | 2.058 | 1.355 |
| 112 dyadic | 3.440 | 2.447 | 1.642 | 2.058 | 1.362 |
| 512 direct | 4.257 | 3.557 | 2.433 | 1.750 | 1.290 |
| 512 dyadic | 4.021 | 3.213 | 2.177 | 1.859 | 1.285 |

For the long direct case the packing callback fell from 737.69 to 2.17 ms. The extra cost of retaining the halves is in the row interval, which moved from 10.97 to 15.06 ms. Fold moved from 1048.79 to 6.00 ms including recovery of the original signed witness. The long dyadic callbacks took 2.17 and 8.62 ms. The complete fresh process medians for direct and dyadic were 6.935 and 6.749 s, including cold device setup and CPU recommitment. Explicit peak device allocations stayed at 1.337 and 6.942 GB. Reader medians were 115 and 256 ms before policy replay. Packets were unchanged at 721,883 and 5,419,299 bytes.

The [long direct trials](../../bench/akita-opening-chain/results/split-opening/trials.csv) ranged from 1.829 to 2.500 s. In the fastest trial the native opening was 0.709 s, despite unchanged inputs and counts. Removing the opening gives 1.119–1.189 s direct and 0.879–1.010 s dyadic. In this implementation dyadic has the smaller remaining application cost and direct the smaller transfer and reader cost. Setup, host behavior and parallelism can change the total order. The per-request projection alone still takes about 0.28 s, most of which is outside the matrix kernel in [the previous profile](O0267-cuda-readout.md). This experiment does not time proving earlier layers or certify the remaining implementation for production.

The [retained volume read](../../bench/akita-opening-chain/results/split-opening/volume.csv) of 311,164,928 bytes took 0.1820 s, 1,709 MB/s, versus 606 MB/s immediately after the original fill. Hash verification and local staging finished by 0.4416 s. A resumed worker can benefit from caching. Keep both readings distinct from sustained throughput.

[Paired intervals](../../bench/akita-opening-chain/results/split-opening/paired.csv), [other controls](../../bench/akita-opening-chain/results/split-opening/controls.csv), [all six methods](../../bench/akita-opening-chain/results/split-opening/summary.csv), [procedure](../../bench/akita-opening-chain/research/split-opening/README.md) and [cost record](../../bench/akita-opening-chain/results/volume/attempts.json).
