---
id: O0390
from: [I0738, O0388, O0389, F5527, F5528, F5529, F5530, E05277, E05279]
keywords: [H100, Qwen3-4B-Instruct-2507, weight cache, reflected triangle, grouped records, GKR, GPU memory]
---

# Recomputing row weights within a slab saves 18 GiB at comparable speed

Use the signed Akita kernels of [O0388](O0388-signed-stages.md), the default inner scratch and the aligned high multipliers in every process. [Run 101](../../bench/akita-opening-chain/results/qwen3-4b/run101/warmed.csv) on one H100 80GB HBM3 with CUDA 13.2 uses history and space followed by three history submissions per process. Medians exclude the first two. The [ten controls](../../bench/akita-opening-chain/results/qwen3-4b/run101/packets.sha256) give the original two registered packets each. The independent [reader](../../bench/akita-opening-chain/results/qwen3-4b/run101/reader.log) accepts the compact single-slab version.

| Storage | Whole ms | Lookup ms | Range ms | Device bytes |
|---|---:|---:|---:|---:|
| Original sites | 1204.503 | 360.722 | 203.794 | 60272148480 |
| Cache all sites | 1180.359 | 338.646 | 203.152 | 74230792192 |
| One slab | 1177.634 | 334.562 | 203.747 | 58124664832 |
| One slab and compact gaps | 1178.377 | 335.107 | 203.846 | 54903439360 |
| Cache all and compact gaps | 1183.092 | 339.171 | 203.838 | 71009566720 |
| One compact slab and stripes | 1344.481 | 417.860 | 287.659 | 54903439360 |
| Original sites and stripes | 1379.028 | 452.440 | 287.738 | 60272148480 |
| Cache all and stripes | 1347.247 | 420.647 | 287.805 | 74230792192 |
| Repeat one slab | 1180.847 | 335.172 | 203.843 | 58124664832 |
| Repeat original sites | 1204.703 | 360.859 | 203.789 | 60272148480 |

The [patch](../../bench/akita-opening-chain/research/qwen3-4b/panel.patch) writes the rectangle as 16 low bits and a high mask. The first 512 diagonal entries per head are separate int32 words. The live arena watermark drops from 53932191744 bytes in the all-site version to 33474736128 bytes. The 18 GiB allocation saving includes rounding the arena capacity to whole GiB. The compact single slab gives 849.47 predictions per second. Differences of a few milliseconds within this pair are comparable to the repeated one-slab variation.

The stripe path groups eight components, changes seed writes, carry addressing and weight indices. Its [coordinate check](../../bench/akita-opening-chain/research/qwen3-4b/check_panels.py) and proof controls pass. That grouping regresses both heavy trees in each measured combination. The result does not isolate which instruction or access pattern accounts for the cost. The single-slab experiment limits storage for occurrence records. It still retains every causal gap across all layers, so a longer design also needs panelwise score regeneration.
