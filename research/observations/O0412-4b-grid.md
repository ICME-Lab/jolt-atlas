---
id: O0412
from: [I0001, I0722, I0732, I0749, I0750, I0757, I0763, I0764, F5509, F5673, F5675, F5678, F5679, O0408, O0410, E05404, E05412, E05416]
keywords: [Qwen3-4B-Instruct-2507, Q4Head38, H100, GPU-only proving, warmed replay, reproducible archive, verification]
---

# The fixed 4B build verifies 1001 predictions in a 259407-byte proof

The [release](../../qwen3-4b-proof/README.md) integrates the split nine-statistic final range layer, biased addition and wide carry chain. The latter two also apply to the native Akita translation units. The [H100](../../bench/akita-opening-chain/results/qwen3-4b/run122/machine.json) uses CUDA 13.2 and the unchanged [model registration](../../bench/akita-opening-chain/results/qwen3-4b/run122/registration.json) of O0408. Each [process](../../bench/akita-opening-chain/results/qwen3-4b/run122/requests.json) starts with history and space, then runs history three more times. Report the last three medians. There are 24 prompt IDs and 1001 checked predictions on 1024 source positions.

| Process | Load + capture s | Complete transaction ms | Predictions/s | Device allocation bytes |
|---|---:|---:|---:|---:|
| [First](../../bench/akita-opening-chain/results/qwen3-4b/run122/both.log) | 4.102 | 877.063 | 1141.309 | 46315601920 |
| [Second](../../bench/akita-opening-chain/results/qwen3-4b/run122/both2.log) | 4.091 | 876.594 | 1141.919 | 46315601920 |

The first column of times sums the loaded and ready intervals. The transaction interval covers the input upload, integer forward pass, all device challenges, proof generation, opening, mapped result and one stream wait. Disk reads, loading, graph capture, host encoding and independent verification are separate. Peak live arena bytes remain 27387391488. The [phase medians](../../bench/akita-opening-chain/results/qwen3-4b/run122/warmed.csv) include about 220 ms of lookup, 146 ms of openings, 142 ms of inference, 126 ms of range proof and 93 ms of initial commitment and header. The second total is 3.11 percent below the second O0408 measurement. Another 209.26 ms would be required for 1500 predictions/s on this exact request.

All fifteen [packet digests](../../bench/akita-opening-chain/results/qwen3-4b/run122/packets.sha256) agree with [O0408](../../bench/akita-opening-chain/results/qwen3-4b/run119/packets.sha256). The three-worker [history median](../../bench/akita-opening-chain/results/qwen3-4b/run122/reader-phases.csv) was 19.190 ms after registration, with all 1001 predictions and the boundary accepted. All [66 application](../../bench/akita-opening-chain/results/qwen3-4b/run122/reader.log) and [11 native changes](../../bench/akita-opening-chain/results/qwen3-4b/run122/native.log) were rejected. The [distribution](../../bench/akita-opening-chain/results/qwen3-4b/run122/archive.sha256) reproduced across two builds. The [offline check](../../bench/akita-opening-chain/results/qwen3-4b/run122/offline.log) checked 91 inputs against the H100 run, built with a new Cargo home and target, accepted five examples and rejected three substitutions. The [long-context comparison](O0411-paired-forest.md) is a separate conditional executable and is excluded from the package. The release retains the 1024-position limit and prior security assumptions.
