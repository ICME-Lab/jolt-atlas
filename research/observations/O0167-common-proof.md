---
id: O0167
from: [I0432, I0435, I0436, O0162, O0165, O0166, E03037, E03046, E03077, E03079, E03081, E03082]
keywords: [common mass, virtual remainder, grouped Akita opening, projected output, Qwen3-0.6B, public advice, verifier time, signed source]
---

# One high word and virtual slacks shrink a projected attention response

Use the primary R=2²⁰ and K=1 [integer trajectories](O0165-common-quality.md) at WikiText offset 100000 with 1024 positions. At each mask compare disclosure with the [compact proof](../intents/I0436-virtual-mass.md) of exactly the same arithmetic, including all 29360128 final projections. The [four rotations](../../bench/akita-opening-chain/research/common-proof/README.md) ran on an Apple M3 Pro CPU with four Rayon workers in a shared local environment. Times are medians in seconds. Each treatment was in each order position once.

| Metric | Full disclosed | Full compact | Mixed disclosed | Mixed compact |
|---|---:|---:|---:|---:|
| Prepare | 6.451 | 6.228 | 5.673 | 5.585 |
| Early commitment | 0 | 0.041 | 0 | 0.041 |
| Projection including range checks | 0.259 | 0.843 | 0.259 | 0.918 |
| Gap tree | 7.422 | 7.312 | 4.233 | 4.376 |
| Linear reduction | 0.110 | 0.191 | 0.094 | 0.176 |
| Opening | 0.242 | 0.250 | 0.233 | 0.250 |
| After preparation | 8.367 | 8.961 | 5.015 | 5.951 |
| Warm producer | 14.818 | 15.186 | 10.689 | 11.536 |
| Producer with input checks | 15.474 | 15.834 | 11.329 | 12.188 |
| Warm reader | 0.594 | 0.383 | 0.580 | 0.356 |
| Reader with input checks | 1.242 | 1.038 | 1.222 | 1.017 |
| Producer peak RSS in GB | 2.134 | 2.225 | 1.750 | 1.826 |
| Reader peak RSS in GB | 0.888 | 0.784 | 0.887 | 0.783 |
| Framed proof bytes | 1020119 | 1250064 | 608964 | 839068 |
| Side bytes | 121110528 | 262144 | 121110528 | 262144 |
| Response bytes | 122130647 | 1512208 | 121719492 | 1101212 |

The compact full response is 80.76 times smaller including side data, with a larger proof packet. Add 529006816 public input bytes for every treatment when these data also need delivery. All [paired comparisons](../../bench/akita-opening-chain/results/common-proof/ratios.csv) favor disclosure for producer time and compact for reader time at each fixed mask. Hashing the response affects reader time. The compact mixed producer reached 14.140 s on one run. See [all components and ranges](../../bench/akita-opening-chain/results/common-proof/summary.csv), [production](../../bench/akita-opening-chain/results/common-proof/prove.csv) and [verification](../../bench/akita-opening-chain/results/common-proof/verify.csv). In a [serial cost model](../../bench/akita-opening-chain/results/common-proof/serial.csv) the full compact version wins three pairs at an assumed 125 MB/s and one at 1250 MB/s, with a wide spread in the break-even rate.

Every valid proof passed in a separate process. Response hashes repeat per treatment. The two full treatments rejected [40 changes](../../bench/akita-opening-chain/results/common-proof/tamper.csv) including the count-preserving mutation, individual output, range endpoint and native opening. The signed data in this test fit the original 20-bit mass lift without the extended 28-bit envelope. These checks do not extend the conditional analysis to a complete soundness or privacy guarantee.

The [variable-mass stage](O0166-sink-proof.md) stops before the matrix and certifies a different function. Its warm time cannot serve as a matched control for this arithmetic. Compact disclosure here leaves the teacher-forced scores unchanged. The scores alone do not establish generated answer quality, and shortening history changes both the workload and the model.
