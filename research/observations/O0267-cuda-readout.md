---
id: O0267
from: [I0001, I0238, I0565, I0566, F3822, O0266, E03985, E03986, E03988, E03989, E03991, E03994, E03995]
keywords: [H100, CUDA, Qwen3-0.6B, Akita, signed model opening, vocabulary proof, dyadic, paired timings, volume throughput]
---

# On this H100 the long dyadic readout overtakes the direct proof

On one [Secure H100 80 GB HBM3](../../bench/akita-opening-chain/results/cuda-readout/machine.json) with a Xeon Platinum 8462Y+ host, repeat the [four public histories](O0266-vocabulary-proof.md) three times with all six methods. Each pair starts a fresh author and separate reader with four Rayon threads. Accelerate the dense projection, large two-pole product steps, the direct projection or the grouped score polynomial, and the shared signed row contraction. Include transfers and waits. Keep the transcript, small levels, layout construction, exact edges, coefficient construction, final channel rounds and native Akita opening on the host.

All [72 elapsed pairs](../../bench/akita-opening-chain/results/cuda-readout/trials.csv) and [six additional profiled pairs](../../bench/akita-opening-chain/results/cuda-readout/profiles.csv) passed independent verification and full decision replay. Every complete packet matched the Mac SHA-256. The [returned packet](../../bench/akita-opening-chain/results/cuda-readout/receipt.csv) for all 151 targets also passed the original Mac reader. There were 1, 0, 4 and 3 differences from the supplied response in increasing length order, the same as before. Only the second response reproduces completely. The inputs H remain public.

Medians of three warm author intervals in seconds, including the native opening. The final column is the median of the ratios paired by rotation.

| Targets | Direct | Dyadic | Exact 32 | Affine 32 | Exact 16 | Matched direct | Dyadic/direct |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112 | 3.463 | 3.365 | 3.435 | 3.500 | 3.498 | 3.610 | 1.003 |
| 151 | 3.576 | 3.371 | 3.541 | 3.554 | 3.569 | 3.712 | 0.943 |
| 271 | 3.791 | 3.702 | 3.785 | 3.799 | 3.765 | 3.930 | 0.974 |
| 512 | 4.236 | 4.030 | 4.191 | 4.220 | 4.262 | 4.718 | 0.953 |

At 512 targets, the [Mac control](../../bench/akita-opening-chain/results/vocabulary-proof/summary.csv) had 2.483 s direct and 2.825 s dyadic. Here the observed direct range was 4.105–4.254 s versus 4.025–4.037 s for dyadic. The corresponding median after removing the CPU opening from each trial was 1.131 versus 0.889 s. In these two methods the product intervals were 172.9 and 14.5 ms. The coupled sumcheck was 55.5 and 85.8 ms. The native opening alone took 3.119 and 3.144 s. The trial order varies, and there are only three repeats. This experiment changes the host and offloads part of the computation. It cannot isolate a causal hardware effect on total latency.

The reduction in product work comes with a price. At 512 targets dyadic increases the packet from 721,883 to 5,419,299 bytes, reader time from 112 to 259 ms before policy replay, and maximum explicit device allocations from 1.337 to 6.942 GB. The direct matched scale increases communication again to 64,044,711 bytes. The direct author makes 6595 kernel and cuBLAS calls at the instrumented API versus 349 for dyadic. In a separate [device event pass](../../bench/akita-opening-chain/results/cuda-readout/kernels.csv) the measured calls summed to 60.68 versus 20.57 ms. Direct tree descent, coefficients and final reduction of block sums accounted for 51.11 ms. Dyadic expansion, cubic messages and cell folds used 14.41 ms. Optimizing the latter alone has limited leverage in this version.

For [the mounted Q10 cache](../../bench/akita-opening-chain/results/cuda-readout/volume.csv), 11,400 coefficients escaped a signed byte out of 155,582,464. Restore the original i16s before use. A single 311,164,928-byte read immediately after writing took 0.5135 s, 606 MB/s. Hash verification finished by 0.6941 s and staging by 0.7525 s. This includes possible client caching. [Method](../../bench/akita-opening-chain/research/cuda-readout/README.md), [full summary](../../bench/akita-opening-chain/results/cuda-readout/summary.csv), [resource accounting](../../bench/akita-opening-chain/results/volume/attempts.json) and [the next question](../intents/I0567-split-opening.md).

A separate [common-coefficient grid check](../../bench/akita-opening-chain/research/cuda-readout/grid.cpp) matched [3072 samples](../../bench/akita-opening-chain/results/cuda-readout/grid.log) over the first four axes of 256 length-128 groups. It tested the integer difference formula against dense field folds, including zero and one. It does not price the exceptions at smaller block sizes or general coefficient changes.
