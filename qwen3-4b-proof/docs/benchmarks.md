# Qwen3-4B on one GPU (H100 and RTX 5090)

[Run 122 baseline][run] · [Reproduction](reproduction.md)

## What was measured?

The [test cases][fixtures] are named after their prompts. Both store 24 prompt tokens and 1,001 response tokens with greedy decoding and a 1,001-token limit.

| File | What the prompt asks for | Why it is included |
|---|---|---|
| `history.json` | A 2,000-word history of mathematics | The timed request |
| `space.json` | 100 space facts with explanations and examples | Changes the tokens while keeping the same dimensions |

We launched the prover twice on the same [H100 80 GB HBM3][machine]. Each process loaded the model and built its own CUDA Graph, a reusable schedule of GPU operations. This checks repeatability across fresh starts. The two processes do not contribute to a combined throughput figure.

Each launch ran `history → space → history → history → history`. We report the median of the final three history runs. This measures repeated proving of one request after warm-up. It does not average multiple prompts.

| Launch | Load + graph setup | Inference + proof | Proven TPS | GPU allocation increase |
|---|---:|---:|---:|---:|
| [A][a] | 4.102 s | 877.063 ms | 1,141.31 | 43.13 GiB |
| [B][b] | 4.091 s | 876.594 ms | 1,141.92 | 43.13 GiB |

## Timing boundaries, GPU memory and phase breakdown

[Run 122][requests] used SM90, CUDA 13.2, driver 595.112.07 and Python 3.12.3. The host timer starts with upload and ends when the packed proof is available to the host after one stream wait. It includes integer inference, witness generation, commitments, GPU Fiat–Shamir, reductions, the joint opening and return through mapped memory. It excludes checkpoint conversion, setup, file I/O, request encoding and CPU verification.

Peak live temporary storage was 25.51 GiB inside a 26 GiB workspace already included in the 43.13 GiB allocation. Shorter requests still pay for fixed dimensions.

| [GPU phase][phases] in launch A | What it does | Median ms |
|---|---|---:|
| Integer inference | Evaluate the model | 141.807 |
| Initial commitment and header | Bind the trace and initial public values | 93.611 |
| Range proof | Check that integers stay within allowed ranges | 126.399 |
| Prefix reduction | Combine checks on accumulated states | 16.658 |
| Vocabulary screen | Eliminate tokens that cannot win | 0.632 |
| Lookup | Check repeated table accesses | 220.295 |
| Moments | Compute aggregate statistics used by the proof | 41.549 |
| Matrix reduction | Reduce matrix product checks to evaluations | 28.017 |
| Signed trace | Process committed signed intermediate values | 62.242 |
| Opening | Authenticate the final table evaluations | 145.915 |

Medians of individual phases need not sum to the median total.

## Optimized prover (H100 SXM 80 GB and RTX 5090 32 GB)

The current prover preserves the exact Q4Head38 / Q4Pair38 proof statement and produces bit-for-bit identical proofs (`history.proof`, `sum.proof`, `history-pair.proof` SHA-256 matches) while replacing the FP64 forward matmuls with exact INT8 Tensor Core GEMMs, fusing inference packing into `rotate` / `narrow_soft` / `O-proj` / `Down-proj`, privatizing hot lookup and lead histograms, collapsing small sumcheck tails into single-block shared-memory kernels, and fitting cleanly inside a single 32 GiB RTX 5090 via automatic low-VRAM workspace reuse (`Q4_LOW_VRAM`, two-pass `moments` and `trace`).

Measured with CUDA 13.2 using the same two-process `history -> space -> history -> history -> history` schedule (median of the final three history replays):

| GPU | CUDA arch / mode | Load + graph setup | Inference + proof (Launch A / B) | Proven TPS | Peak scratch / Arena | Total GPU allocation |
|---|---|---:|---:|---:|---:|---:|
| H100 80 GB HBM3 (700 W, driver 595.99.02) | `sm_90` (default) | 2.582 s / 2.631 s | **835.034 ms / 834.311 ms** | **1,199 / 1,200** | 23.51 / 25 GiB | 41.74 GiB |
| GeForce RTX 5090 32 GB (driver 595.84) | `sm_120` (auto low-VRAM) | 3.311 s / 3.204 s | **850.366 ms / 850.706 ms** | **1,177 / 1,177** | 11.76 / 12 GiB | 28.74 GiB |
| Run 122 baseline (H100 80 GB HBM3) | `sm_90` | 4.102 s / 4.091 s | 877.063 ms / 876.594 ms | 1,141 / 1,142 | 25.51 / 26 GiB | 43.13 GiB |

Additional workloads (warm median for `sum.json`, single run for `history-pair`):

| Workload | Proof size | H100 80 GB (700 W) | RTX 5090 32 GB |
|---|---:|---:|---:|
| `sum.json` (`32 / 12 / 1`, split) | 208,025 B | 826.555 ms | 843.013 ms |
| `history.json` (`1024 / 1001 / 1`, pair-split) | 463,494 B | 1,473.182 ms (679.5 TPS) | 1,490.353 ms (671.7 TPS) |

Phase breakdown (median of the final three warm `history.json` replays):

| GPU phase | Run 122 H100 (ms) | Optimized H100 (ms, Launch B) | Optimized RTX 5090 (ms, Launch A) |
|---|---:|---:|---:|
| Integer inference (`forward`) | 141.807 | 105.325 | 148.115 |
| Initial commitment and header (`lead`) | 93.611 | 90.176 | 61.296 |
| Range proof (`range`) | 126.399 | 127.818 | 149.600 |
| Prefix reduction (`prefix`) | 16.658 | 16.752 | 15.357 |
| Vocabulary screen (`exact`) | 0.632 | 0.610 | 0.596 |
| Lookup (`lookup`) | 220.295 | 213.961 | 220.163 |
| Moments (`moments`) | 41.549 | 42.174 | 36.058 |
| Matrix reduction (`matrix`) | 28.017 | 28.232 | 19.229 |
| Signed trace (`trace`) | 62.242 | 62.433 | 79.776 |
| Opening (`openings`) | 145.915 | 146.888 | 119.840 |
| **Total warm median** | **877.063** | **834.311** | **850.366** |

## What has been measured beyond 1,024 positions?

The full release supports up to 1,024 positions. A [separate experiment][long] records diagnostic data during inference and proves part of causal attention. The first three columns after length are [single-pass measurements][causal] with the cached schedule. Only the first row has measured full-proof results.

| Positions | Forward s | Partial attention proof s | Live workspace GiB | Full s | TPS | GPU GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.171 | 0.127 | 16.57 | 0.877 | 1,141 | 43.13 |
| 4,096 | 0.727 | 1.500 | 25.63 | ~4.54 | ~897 | ~52.2 |
| 8,192 | 2.464 | 5.588 | 37.73 | ~12.68 | ~644 | ~64.3 |
| 16,384 | 9.039 | 22.710 | 41.26 | ~41.01 | ~399 | ~67.8 |

For T positions the projection counts T − 23 predictions and assumes the remaining work scales linearly. Time in seconds is `forward + partial proof + (0.877 − 0.171 − 0.127) × T/1024`. Memory in GiB is `43.13 + live workspace(T) − 16.57`, assuming reuse of every other buffer.

The experimental harness reserves 59.59 GiB. It omits address proofs, binding counts to labels, the causal query–key reduction and Akita openings. Their scaling could change both estimates substantially. Dense causal attention still takes quadratic work with [tiled memory reuse][flash]. These projections do not establish that a full long-context proof fits on one H100.

[run]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/observations/O0412-4b-grid.md
[fixtures]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/research/qwen3-4b/job.py#L175-L177
[machine]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/machine.json
[a]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/both.log
[b]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/both2.log
[requests]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/requests.json
[phases]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/warmed.csv
[long]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/observations/O0411-paired-forest.md
[causal]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/causal.csv
[flash]: https://arxiv.org/abs/2205.14135
