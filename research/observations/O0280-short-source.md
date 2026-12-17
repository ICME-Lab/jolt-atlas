---
id: O0280
from: [I0001, I0053, I0265, I0559, I0565, I0566, I0567, I0578, I0579, F3873, F3874, F3875, F3876, F3877, O0266, O0269, O0275, O0279, E04069, E04070, E04073, E04076, E04080, E04081]
keywords: [H100, CUDA, Qwen3-0.6B, signed byte, cold registration, Akita, readout, exact correction, one digit, proof latency]
---

# A signed byte plus 11400 corrections reduced warm time in 18 of 24 pairs

Use the [original split readout](O0269-split-opening.md) with its unchanged executable and PTX. Compare its contract at 12 signed bits with two [one-digit schedules](O0279-width-catalog.md), using identical Q10 vocabulary integers, supplied histories, public directions and policy. At 10 bits the whole vocabulary fits. At 8 there is an additional 68400-byte public list, fixed once, disclosing every nonzero quotient and position. Either new model identity requires its own registration. These are signed storage widths. The real-valued grid keeps its step of 1/1024 in every case.

All [three native controls](../../bench/akita-opening-chain/results/short-source/audit.csv) on 151 targets and [72 rotated trials](../../bench/akita-opening-chain/results/short-source/trials.csv) on 112 and 512 targets passed both verification and the policy replay on [one H100](../../bench/akita-opening-chain/results/short-source/machine.json). Each proof used one packing and one sparse call. The two 256-coefficient schedules used one and two packing bits and challenge mass 31 and 51, respectively for 8 and 10. The 1024-coefficient control used three bits and mass 31. The array audits compared all returned components against the native producer in process. All control proofs matched the previous digests. All three [transferred packets](../../bench/akita-opening-chain/results/short-source/receipt.csv) also passed the isolated Mac reader. The [preflight](../../bench/akita-opening-chain/results/short-source/local.csv) covered reconstruction and rejected each altered list and truncated packet.

## Measured workload

[Median times](../../bench/akita-opening-chain/results/short-source/summary.csv) in seconds. Each row uses all six permutations. Warm includes the CPU recursive backend and the device application. Wall covers one fresh author including model read, recommitment and device initialization. The last column counts warm wins over 12 for the 10 and 8 alternatives.

| Targets | Method | Warm 12 | Warm 10 | Warm 8 | Wall 12 | Wall 10 | Wall 8 | Wins 10, 8 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 112 | Direct | 1.376 | 1.155 | 1.235 | 6.331 | 4.876 | 5.498 | 4, 4 |
| 112 | Dyadic | 1.205 | 1.149 | 1.088 | 6.051 | 5.012 | 5.374 | 4, 5 |
| 512 | Direct | 2.153 | 2.176 | 1.869 | 7.128 | 5.850 | 6.137 | 3, 5 |
| 512 | Dyadic | 1.914 | 1.877 | 1.773 | 6.878 | 5.682 | 5.955 | 4, 4 |

All 24 wall comparisons against 12 favored 10 and all 24 favored 8. Across the 24 timing observations per layout the model stage medians were 4.537, 3.314 and 3.816 seconds for 12, 10 and 8. These include 2.038, 2.022 and 2.069 seconds of device setup. The corresponding native opening medians were 1.015, 0.939 and 0.886. Each of the two callbacks had a median below 6 ms in each layout. There is substantial variation elsewhere. On the long direct case the 12-bit warm interval ranged from 1.981 to 2.351 s. The 10-bit interval ranged from 1.723 to 2.259 s and the byte version from 1.798 to 2.175 s. A small ranking difference on these requests does not establish an ordering across workloads.

On the long pair, peak explicit device allocations were unchanged at 1.337 GB direct and 6.942 GB dyadic. Host peak stayed below 3.78 GB. Direct packets for 12, 10 and 8 occupied 721883, 721654 and 721786 bytes. Dyadic packets occupied 5419299, 5419240 and 5419070 bytes. Warm native reader medians were 117–119 ms direct and 267–273 ms dyadic before policy replay. The extra registration list would outweigh the savings on a single request. The [mounted read](../../bench/akita-opening-chain/results/short-source/volume.csv) of the cached 311164928 bytes took 0.17849 s at 1743 MB/s. Hash checking and local staging finished at 0.44451 s. Repeated access can benefit from caching.

The [procedure](../../bench/akita-opening-chain/research/short-source/README.md) leaves the local matrix in i16 and uses the same score computation. The smaller plane applies to Akita only. The result gives an exact alternative with fewer declared source digits on these public readouts. The experiment does not measure the O projection, a new arithmetic procedure, proof of the preceding trace, reuse in a long-lived server or the combined [model opening](../intents/I0575-deferred-updates.md).
