---
id: O0285
from: [I0585, I0586, O0284, E04146, E04147]
keywords: [H100, Qwen3-0.6B, virtual remainder, catalog, transfer volume, device residency, signed fold, Akita]
---

# Paired timings with preplanned native schedules

A resumed [H100 80GB HBM3](../../bench/akita-opening-chain/results/shipping/roots/machine.json) with 12 CPU workers used the application catalog and device code for signed coefficient packing and folding. One diagnostic pass also checked native calculations against host code. Its 56.716 s includes those checks. Two [volume reads](../../bench/akita-opening-chain/results/shipping/roots/volume.json) reused the converted model at 1967 and 1714 MB/s. Setup and registration are [separate](../../bench/akita-opening-chain/results/shipping/roots/processes.csv).

The four ordinary [online timings](../../bench/akita-opening-chain/results/shipping/roots/trials.csv) on 1024 sources and 1001 predictions were 46.883, 45.887, 45.551 and 46.091 s in explicit, implicit, implicit and explicit order. The middle two shared a process. Both routes gave the same packet hashes as their respective controls in [the pilot](O0284-connected-h100.md). The independent [reader](../../bench/akita-opening-chain/results/shipping/roots/transfer.csv) accepted all three distinct files, including the non-power-of-two case. Both full histories agreed at 976 targets and first disagreed at index 39. This proves an evaluation of the supplied history. Strict generation must fail for that history.

[The second implicit pass](../../bench/akita-opening-chain/results/shipping/roots/phases.csv) spent 18.082 s on weighted lookup including its late group, 8.217 s on inference and 4.370 s on trace reduction. Application copies totaled 26,980,653,256 B to the device and 9,751,119,248 B back. These are cumulative wrapper counts. The maximum live device allocation tracked by that wrapper stayed at 8,978,104,368 B. The arithmetic benefit of removing 57 planes does not directly predict latency in a mixed CPU and GPU author. Process reuse, device kernels and schedule selection confound attribution across these runs.
