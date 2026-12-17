---
id: O0272
from: [I0566, I0567, I0572, O0267, O0269, E04020, E04021, E04022, E04024, E04030]
keywords: [Akita, Metal, CUDA, B300, Keccak, Spongefish, grinding, sumcheck, duplex rate, fold response]
---

# A 32-byte challenge had different costs in the application and opening

The [64 instrumented Mac runs](../../bench/akita-opening-chain/results/opening-transcript/times.csv) reproduced every one of 24 H100 packet digests. The original reader accepted each. Four cases ran three times per detail setting, the others once. The application and native recursive transcript both ran on the host. The C++ control for the sparse callback reloaded the matrix. Other local tasks were active, so use timings here only to locate work. See the [counting conventions](../../bench/akita-opening-chain/research/opening-transcript/README.md).

For the direct 512-target request 1245, 9,566 ordinary 32-byte application squeezes each consumed one permutation. Within the opening all 381 ordinary 32-byte squeezes consumed zero additional permutations, as shown in the [message counts](../../bench/akita-opening-chain/results/opening-transcript/messages.csv). Work squeezes, longer outputs and absorbs still permuted the state. The Keccak duplex has a 136-byte rate. An 8-byte work check can leave 128 bytes for a following draw. The number of 32-byte API calls alone gives neither the permutation count nor the number of host-device round trips.

Per distinct packet with the individual sponge clocks off, [sumcheck work](../../bench/akita-opening-chain/results/opening-transcript/work.csv) always had 353 sites. There were 212 two-bit and 141 three-bit sites. All searches, including previews, took between 4,048 and 14,662 candidates. Four rejected previews occurred across the 24 packets. Median work time was 1.594 ms, with 0.483 ms in sumcheck. The medians of the individual shares of native time excluding packing and sparse callbacks were 0.367% and 0.129%.

The [Metal benchmark](../../akita-gpu-prover/BENCHMARKS.md) reported 4.317 ms search and 1.015 ms acceptance in its nine-bit stress case. Its degree-priced case had a different ordering. For [the earlier CUDA setup](../../cuda/qwen/README.md) see the historical cuda/akita sources at 3a68ad68 and the a9bb9475a snapshot. That build omitted round work and retained interstage work. The fold response kernel first squeezed the candidate stream in one warp, then decoded and tested it in parallel.

All six [B300 marker pairs](../../bench/akita-opening-chain/results/opening-transcript/b300.csv) preserved the entire proof. For the dense direct setup the median unmarked opening was 110.899 ms and the marked opening 111.367 ms. Response searches occupied 44.332 ms including 38.921 ms in the first fold, which passed its first attempt. One-hot measured 56.798 ms unmarked and 6.812 ms in those searches. These intervals include response arithmetic and cannot isolate hash time. They cannot price enabling round work. The model, device and execution path differ from the current public vocabulary proof.
