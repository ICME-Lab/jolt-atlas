# Benchmark results

This directory records the aggregate measurements from the Akita and BitZ benchmark runs. The JSON files keep the input shape, timing units, and measurement conditions where available. Raw logs, profiler databases, benchmark inputs, proofs, and binaries stay in the local run directories.

## Akita

- [B300 one-hot vs dense, 2 GiB equivalent](akita/b300-onehot-vs-dense-2gib.json)
- [B300 one-hot vs dense, 4 GiB equivalent](akita/b300-onehot-vs-dense-4gib.json)
- [M3 Pro one-hot vs dense, 2 GiB equivalent](akita/m3-pro-onehot-vs-dense-2gib.json)
- [B300 Stage 2 A/B comparison, 4 GiB dense input](akita/b300-dense-stage2-ab-4gib.json)
- [M3 Pro vs B300, 4 GiB dense input](akita/m3-pro-vs-b300-dense-4gib.txt)
- [Earlier CUDA profiling and commitment results](../akita-cuda-bottlenecks.md)

The one-hot comparisons use the same logical coefficients and opening claim for both encodings. The GPU runs use the direct dense and one-hot schedules. The older 4 GiB dense runs use the recursive schedule and a different VRAM measurement method.

## BitZ

- [Maximum-input opening on B300](bitz/b300-ligerito-max/report.md)
- [Ligerito opening across inputs and security settings](bitz/b300-ligerito-c13b2e6/report.md)
- [Column folding and GKR](bitz/b300-column-gkr-ad19115/report.md)
- [GKR sweep](bitz/b300-gkr-sweep/report.md) and [GKR diagnostics](bitz/b300-gkr-diagnostics/report.md)
- [GKR optimization sweep](bitz/gkr-optimization-95572d3/report.md) and [stage comparisons](bitz/gkr-optimization-95572d3/stage-comparison.json)
- [Post-GKR sweep](bitz/b300-post-sweep-aaf6f47/report.md)
- [Opening prefix A/B comparison](bitz/b300-opening-ab-0a00ee2/report.md) and [GPU phase breakdown](bitz/b300-opening-ab-0a00ee2/prefix-trace-breakdown.json)
- [M3 Pro vs B300 opening prefix](bitz/mac-m3pro-opening-prefix/comparison.json)
- [Earlier CPU and B300 GKR measurements](bitz/b300-cpu-vs-gpu-gkr/aggregate.json)
