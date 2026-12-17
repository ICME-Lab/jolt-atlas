---
id: O0288
from: [I0587, O0285, O0286, F3912, F3915, F3916, F3917, F3919, F3923, F3925, F3926, E04165, E04166, E04172, E04173]
keywords: [Qwen3-0.6B, H100, GPU prover, CUDA Graphs, Akita, Fiat-Shamir, inference proof, end-to-end latency, weighted histogram]
---

# A prepared H100 returned an independently accepted 1001-target proof in 1.24 seconds

The [new author](../../qwen3-proof/device/main.cu) takes only the encoded policy, limits and token IDs once its public shape and pinned model are resident. From the first upload to the single final wait it issues a fixed sequence of graph launches, including independent native openings. GPU code produces all public rows, challenge bytes, round work and framing. The measured wall interval includes copying the complete packet into mapped host memory. Host file I/O, model registration, allocation, graph construction and the [Rust reader](../../qwen3-proof/src/device.rs) are separate. A verifier recomputes the policy decisions from authenticated scores. This is a public evaluation with disclosures, with no claim of zero knowledge or complete formal verification.

Two separately provisioned H100 80 GB HBM3 jobs used CUDA 13.2 in US-CA-2. In each deployment the original 1024-source, 1001-target supplied history gave 976 matches with first difference at zero-based index 39. All prediction IDs agreed with [O0285](O0285-catalog-pair.md), including those after that mismatch. The 244-source top-20 history reproduced all 151 requested tokens with a valid boundary. On a 13-source case the graph also replayed the original bytes after an intervening prompt edit. Every independent [packet digest](../../bench/akita-opening-chain/results/qwen3-device/run46/verified.csv) matched across the volume transition. [Reader checks](../../bench/akita-opening-chain/results/qwen3-device/run48/reader.csv) include rejecting 27 corruptions and distinguishing strict reproduction from valid evaluation.

| Input and counters | [First job](../../bench/akita-opening-chain/results/qwen3-device/run46/replay.csv), ms | [Second job](../../bench/akita-opening-chain/results/qwen3-device/run48/replay.csv), ms | Bytes |
|---|---:|---:|---:|
| 13 / 3, one word | 349.63, 348.19 | 350.52, 348.57 | 3227930 |
| 244 / 151, one word | 545.32, 543.58 | 546.17, 544.64 | 6567442 |
| 1024 / 1001, one word | 1241.73, 1240.56 | 1244.19, 1242.79 | 17787448 |
| 1024 / 1001, two words | 1237.29, 1235.61 | 1239.03, 1237.84 | 17787448 |

[Setup on the second deployment](../../bench/akita-opening-chain/results/qwen3-device/run48/setup.csv) took 3.964 seconds including a warm volume load for the large one-word case, plus 0.127 seconds of graph preparation. The CUDA free-memory change after preparation was 58.95 GiB. That includes reserved capacity. The highest allocated offset in the reusable arena was 26.98 GiB, a subset of that reservation. This workload transferred 4128 bytes in. It has an explicit low digit, a fixed histogram allocation and stacked, signed openings. The older mixed author has a different transcript, representation and hardware split. The observed factor of about 37 in wall time cannot be attributed to a single change.

The long replay spent about 383 ms on range products, 296 ms on joint lookup, 294 ms on three openings, 151 ms on inference with disclosures and trace commitment, 70 ms on trace reduction and 47 ms on the remaining work. On both jobs the two-word scatter saved about 5 ms in lookup but took about 0.25 ms longer in exact score reduction. Both gave identical packets. The fixed order and small number of replays preclude a universal scheduling recommendation.
