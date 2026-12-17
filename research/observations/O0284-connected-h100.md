---
id: O0284
from: [I0585, I0586, O0283, E04134, E04139, E04142, E04144, E04145, E04146]
keywords: [Qwen3-0.6B, H100, Akita, full inference proof, once24, hidden state, implicit residual, hardware transfer, exact greedy, sampled response]
---

# Two complete proof routes with the same CUDA author

The first [connected trial](../../bench/akita-opening-chain/results/shipping/pilot/trials.csv) used the application at `d5cc65f56`, one [H100](../../bench/akita-opening-chain/results/shipping/pilot/machine.json), a CPU author component with 12 Rayon workers, and independent readers. The same registered weights and request content were used in both arms. The CUDA author used binary64 projections with exact integer splitting, a radix-two range tree and a fractional occurrence tree on the GPU. The CPU handled the nonlinear expressions, sumcheck endpoints, commitments and native Akita openings.

Each elapsed time includes the forward evaluation, projection, checks, transfers, all three openings, packet encoding, file creation, write and flush. The [process figures](../../bench/akita-opening-chain/results/shipping/pilot/processes.csv) report registration and initialization separately. Time excludes tokenization, generating the response, downloading weights and offline conversion.

| Request | Live | Targets | Matches | Committed Lo, s | Implicit Lo, s |
|---|---:|---:|---:|---:|---:|
| Capital | 25 | 2 | 2 | 16.525 | 17.510 |
| Sample 525 | 163 | 112 | 111 | — | 26.240 |
| Sample 996 | 244 | 151 | 151 | 29.962 | 27.600 |
| p1001 | 1024 | 1001 | 976 | 72.927 | 66.243 |

The [integer hashes](../../bench/akita-opening-chain/results/shipping/pilot/integer.json) match the separate reference for all 557 target rows in items 996, 525 and 681. Both [Mac readers](../../bench/akita-opening-chain/results/shipping/pilot/transfer.csv) accepted all seven original packets. Reader zero repeated planning. Reader one used an application-embedded catalog. Sample 525 had its first disagreement at index 3. The original p1001 history disagreed at 25 positions, starting at index 39. Complete evaluation holds in those cases. Strict generation does not.

## Single p1001 controls

| Quantity | Committed Lo | Implicit Lo |
|---|---:|---:|
| Early planes | 451 | 394 |
| Early dense MiB | 902 | 788 |
| Prefix sumcheck, s | — | 1.095 |
| Trace commitment including search, s | 8.817 | 4.341 |
| Joint lookup including late group, s | 24.292 | 23.458 |
| Final trace reduction, s | 5.105 | 4.424 |
| Trace opening, s | 6.587 | 5.150 |
| Model opening, s | 10.845 | 10.038 |
| Peak CUDA allocation counted, GiB | 8.362 | 8.362 |
| Process maximum RSS, GiB | 9.770 | 9.237 |
| Packet bytes | 18321064 | 18321725 |

[Full phase records](../../bench/akita-opening-chain/results/shipping/pilot/phases.csv) use host elapsed time at synchronized boundaries. Device counters cover explicit allocations and copies through the application wrapper. They omit CUDA runtime, context and cuBLAS memory. Host RSS is the maximum over the process. The explicit process also ran two earlier requests. The [earlier M3 Pro](O0283-shipping-counts.md) used a different arithmetic specification, proof composition and memory counter. No algorithmic speed ratio follows from comparing the machines.

The [mounted model](../../bench/akita-opening-chain/results/shipping/pilot/volume.json) read at 1927 and 2078 decimal MB/s immediately after the first fill. The on-demand search cost depends on the profile. Run paired trials with precomputed shapes and balanced order before selecting a boundary representation. The present cut removes 114 MiB of early material and leaves the maximum CUDA allocation intact. It still creates Lo for range testing. A backward challenge chain across layers is unnecessary for this cut.
