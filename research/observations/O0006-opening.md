---
id: O0006
from: [I0142]
keywords: [FlashProve, synthetic MoE, H100, CUDA, weight reduction, Akita opening, throughput]
---

# Openings still dominated after moving weight reduction to the GPU on a small model on the same H100

We used FlashProve's public synthetic MoE with 64 positions, 16 inputs and 49 predictions, running each of 2 request types 8 times. On one H100 80GB HBM3 the original batched 2 requests while Akita produced one proof per request. The Akita path ran the official integer inference and projection onto fixed weights in CUDA, with sumcheck and opening on the host. We compared the interval from completion of the first 2 requests to completion of the last 2.

- The [original](../../bench/akita-opening-chain/results/roomy/h100/native-releases.json) processed 97.94 input positions per second and the [Akita version](../../bench/akita-opening-chain/results/roomy/h100/cuda-releases.json) processed 26.79. They completed 74.98 and 20.51 predictions per second respectively.
- [Internal prover timings](../../bench/akita-opening-chain/results/roomy/h100/cuda.log) gave a median of 0.775 ms for weight reduction. The Akita opening interval had a median of 2.205 seconds and totaled 31.636 seconds over 16 requests. Improving inference or weight reduction alone leaves that cost in place.
- Mean communication per request was 4,155,605.5 bytes for the [original](../../bench/akita-opening-chain/results/roomy/h100/native-checked.json) and 8,472,291 bytes for [Akita](../../bench/akita-opening-chain/results/roomy/h100/cuda-checked.json), including 8,393,188 bytes of public intermediates in the latter. Counts exclude the request, final ID and preregistration.

See [measurement scope and reproduction](../../bench/akita-opening-chain/research/roomy/README.md). Resident model size, batching, execution environment and treatment of privacy differ. The results compare two implementations of the same small computation. They cannot isolate Akita's own speed or establish a ratio for long contexts.
