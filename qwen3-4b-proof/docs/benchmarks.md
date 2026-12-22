# Qwen3-4B on one H100

[Run 122][run] · [Reproduction](reproduction.md)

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
