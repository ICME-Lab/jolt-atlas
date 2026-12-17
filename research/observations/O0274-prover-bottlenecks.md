---
id: O0274
from: [I0559, I0565, I0566, I0567, I0572, I0574, O0266, O0267, O0269, O0272, O0273, E04034, E04035, E04036, E04037]
keywords: [Akita, CPU, H100, vocabulary proof, bottleneck, product tree, sumcheck, native opening, partial measurement]
---

# Warm proof generation depends on where the reduction runs

The workload is the registered Qwen3-0.6B public vocabulary readout. It begins with supplied H. Warm time includes the application and one opening. Model loading, commitment creation, CUDA initialization and writing the final packet are outside it. Time to prepare the model can dominate a fresh process. The numbers below cover one request with 512 target positions, not full-model autoregressive inference.

## Repeated reference measurements

Seconds for request 1245. Each column is a median. The [CPU runs](../../bench/akita-opening-chain/results/vocabulary-proof/rotation.csv) have six rotations on Apple silicon. The [CUDA runs](../../bench/akita-opening-chain/results/split-opening/trials.csv) have three rotations with both source callbacks on H100. Their hosts differ, so the rows establish within-run priorities only.

| Execution | Layout | Model preparation | Warm | Product | Dense sumcheck | Opening |
|---|---|---:|---:|---:|---:|---:|
| CPU | Direct | 1.082 | 2.483 | 1.051 | 0.020 | 0.572 |
| CPU | Dyadic | 1.081 | 2.825 | 0.041 | 1.355 | 0.579 |
| CUDA with CPU recursion | Direct | 4.199 | 2.433 | 0.179 | 0.055 | 1.298 |
| CUDA with CPU recursion | Dyadic | 4.192 | 2.177 | 0.015 | 0.088 | 1.298 |

For the longer CPU readout the largest measured interval was the product for direct words and the dense sumcheck for grouped words. For request 525 with 112 targets the opening instead occupied 0.566 of 1.105 s direct and 0.569 of 1.161 s dyadic on CPU. With CUDA the opening was the largest named interval at both lengths. For the 512-target direct case the earlier [paired breakdown](O0269-split-opening.md) leaves about 1.29 s after the source callbacks. This interval still includes CPU recursion. It is neither a GPU kernel time nor a measurement of Keccak alone.

## Same-host partial check

The [two returned pass lines](../../bench/akita-opening-chain/results/slab-device/partial.log) came from an Intel Xeon Platinum 8462Y+ host with an H100. Both instrumented proofs matched the reference packet and passed independent reading and policy checks before the controller printed the pass. Seconds are single samples, rounded to three decimals.

| Direct 1245 | Warm | Product | Opening |
|---|---:|---:|---:|
| CPU only | 8.451 | 3.477 | 3.050 |
| CUDA with CPU recursion | 2.015 | 0.182 | 0.821 |

The user stopped the study during the first rotation. These two samples support the direction of the change in cost. They cannot establish a stable speed ratio or name the most expensive kernel. The detailed native phases, individual GPU timings, short case, grouped case and capped device controls did not reach the controller. The previous independent [local transcript measurements](O0272-opening-transcript.md) put the median work share below one percent of the opening after callbacks. That share has not been measured on this host. No nonce policy changed.

## Open questions

Separate CPU preparation and recursive sumchecks inside the hybrid opening, including any remaining untimed part. Preserve the same challenges and distinguish message waits from actual Keccak permutations. Then compare the [predicted reduction in readbacks](O0273-product-slabs.md) with device counters at fixed score policy and cap-specific packet pins. [The archived worker](../../bench/akita-opening-chain/research/slab-device/README.md) describes the missing control and how to preserve partial results. All of this is pending.
