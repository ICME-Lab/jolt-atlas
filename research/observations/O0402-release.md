---
id: O0402
from: [I0722, I0735, I0739, I0743, I0744, O0354, O0399, E05320, E05323, E05324, E05326]
keywords: [Qwen3-4B-Instruct-2507, H100, Q4Head37, proof generation, offline reader, signed registration, paired opening]
---

# The integrated 4B author takes 987 ms at 1001 predictions

[Run 113](../../bench/akita-opening-chain/results/qwen3-4b/run113/warmed.csv) uses the checked-in [application](../../qwen3-4b-proof/README.md) on one [H100](../../bench/akita-opening-chain/results/qwen3-4b/run113/machine.json). The history fixture has 24 prompt IDs, 1001 supplied response IDs and a limit of 1001. The 1024 executed positions include prefill and produce 1001 target comparisons. Each of two fresh processes runs history, space, then history three times. Time from one upload through mapped return and one wait. Report medians of the final three in each process.

| Process | Setup s | Replay ms | Predictions/s | Packet bytes | Device allocation delta GiB |
|---|---:|---:|---:|---:|---:|
| [First](../../bench/akita-opening-chain/results/qwen3-4b/run113/both.log) | 3.972 | 987.025 | 1014.16 | 259457 | 43.13 |
| [Second](../../bench/akita-opening-chain/results/qwen3-4b/run113/both2.log) | 4.055 | 986.949 | 1014.24 | 259457 | 43.13 |

In the first process, the phase medians include 141.82 ms for inference, 92.93 ms for the header and trace commitment, 136.65 ms for the range argument, 290.14 ms for lookup, 85.65 ms for the trace reduction and 147.54 ms for the joined opening. Live arena bytes peak at 27031498752 through lookup and 27385294080 through all phases. The reserved arena is 26 GiB. The setup includes model loading, the registered root and graph capture. Disk I/O of the proof, input encoding, independent verification and model conversion are outside the transaction. These are measurements of one fixed input and draw sequence.

## Verification

The [independent reader](../../bench/akita-opening-chain/results/qwen3-4b/run113/reader-phases.csv) takes 19.423 ms for history and 19.351 ms for space, median of four timed passes after one warm round with three workers on the local Mac. The five shipped examples cover both greedy histories, a short arithmetic example, a sampled target and a paired history. The [controls](../../bench/akita-opening-chain/results/qwen3-4b/run113/reader.log) check mismatches, stop conditions and changed words. A report may certify 1000 matches in 1001 or 11 matches in 11 with an invalid boundary. Both fail the strict command. The [isolated native checks](../../bench/akita-opening-chain/results/qwen3-4b/run113/native.log) reject all 11 edits. The 15 [packet files](../../bench/akita-opening-chain/results/qwen3-4b/run113/packets.sha256) match run 109 byte for byte.

The [archived registration](../../bench/akita-opening-chain/results/qwen3-4b/run113/registration.json) uses one signed root at log size 32. The 128 additional public bytes compared to Q4Head34 and the conditional charges of I0743 and I0744 remain. This result makes no general inference-quality or overall security-bit claim. The [offline test](../../bench/akita-opening-chain/results/qwen3-4b/run113/offline.log) verifies all examples with an empty Cargo cache and checks the included files against the GPU job. Use [the digest](../../bench/akita-opening-chain/results/qwen3-4b/run113/archive.sha256) to identify this exact build. The previous trial patches have the application at b6d2e9112 as their base.
