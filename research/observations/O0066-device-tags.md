---
id: O0066
from: [I0213, F0175, F0945, F1455, O0065]
keywords: [CUDA, Akita, transcript latency, independent tags, barycentric coordinates, H100, proof of work]
---

# Five shorter draws save several milliseconds even without search

On one [H100 80GB HBM3](../../bench/akita-opening-chain/results/device-tags/device.json), the five p1001 shapes for four windows used 13,297 independent extension elements. [At local 120](../../bench/akita-opening-chain/results/device-tags/profiles.csv) their median sum of device event times was 4,889.120 µs under the fixed-error prices. The five tensor draws used 111 elements and took 136.080 µs including expansion. Neither needed a work word. The [largest site](../../bench/akita-opening-chain/results/device-tags/sites.csv) took 3,349.328 µs with independent weights and 27.600 µs with seven four-way axes. The counter test alone took 524.320 and 35.344 µs. One serial sponge dominates the long model draw.

At the same price the two large comparisons separately took a median 1,483.712 µs in the original shape and 449.616 µs with four windows and four slopes. Expected work falls from 2,097,152 to 524,288 trials. Summing seven times by sample and then taking the median gives 1,612.160 and 584.304 µs with short tags in both cases. At local 128 the corresponding medians were 415.297 and 79.664 ms. Those searches have high variance. For the latter shape the sample mean and maximum were 94.924 and 367.990 ms.

These [synthetic sessions](../../bench/akita-opening-chain/research/device-tags/README.md) have a fresh public header per job, target and sample. Each of the 27 shapes ran 32 times at each of five targets. The ordinary reader agreed on all [4,320 challenge and continuation digests](../../bench/akita-opening-chain/results/device-tags/verified.csv), the low-price writer reproduced 3,296 work strings, and the host checked 4,665,995 expanded elements through digests. The aggregate rows reuse matching samples. No intervening application arithmetic, commitment, opening, end-to-end soundness estimate or peak memory measurement is included. The use of fixed errors and the assignment of loss to each continuation are separate obligations.
