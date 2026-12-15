---
id: O0074
from: [I0142, E01879]
keywords: [FlashProve, routed MoE, prefill, resident prover, H100, Akita opening, steady throughput]
---

# Openings took four fifths of the serial Akita time on the matched small MoE

In [I0142](../intents/I0142-roomy.md) the official prover processed a pair of requests together. The Akita prover used one resident process but proved each request separately. Each request covered 64 positions and 49 predictions. The [seven intervals after the first pair](../../bench/akita-opening-chain/results/roomy-pair/baseline.csv) cover 33.4433 s for Akita and 9.1488 s for FlashProve. The [host opening calls](../../bench/akita-opening-chain/results/roomy/h100/cuda.log) took 26.8728 s in total. Commitments took 0.1830 s and reductions 4.3900 s. The latter include waiting for inputs. The outer Python intervals overlap those three calls.

Halving just the opening time would give 2.858 s per pair. Matching the original mean of 1.307 s with the other work unchanged would leave only 0.368 s for an opening per pair. Neither value predicts the time of a batched implementation. The old H100 run used four Rayon workers, a static Linux executable and CUDA for inference and row projection. The timings exclude registration and standalone verification.
