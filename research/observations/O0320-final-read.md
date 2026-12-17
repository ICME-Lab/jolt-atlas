---
id: O0320
from: [I0613, I0614, O0029, O0036, O0312, O0316, O0319, F4170, F4171, F4172, F4173, F4174, E04370, E04371, E04377, E04378, E04379, E04380, E04381, E04383, E04384]
keywords: [Qwen3-0.6B, H100, final hidden state, auxiliary comparison, range products, verifier time, public data, proof bytes, causal attention]
---

# Checking the last direction with two integers per prediction

The [final read](../intents/I0614-final-read.md) replaces a second copy of the entire last hidden vector with a reported squared norm and squared distance. One new signed plane holds C. The two checks share one additional moment product with the original H. All 149 coarse vocabulary tiles now terminate at one query on C. Exact edges use the registered gain on H. A different valid C may change the cost of checking outsiders. It cannot change the exact scores required by the policy. The [integer and moment results](../Akita/FinalRead.lean) rely on prior binding, range and transpose checks.

## Overlapping experiments

The 24-token prompt, 1,001 predictions, 1,024 positions, model pin and independent-vector policy are identical to [run 70](O0319-row-cost.md). Run 72 measures its last arm again alongside the new one. The H100 workers differ across these experiments. Compare the two rows within a run. No resolution of a sub-millisecond speed change is assumed.

| Run and variant | Bytes | GPU median ms | Reader median ms | Reservation bytes |
|---|---:|---:|---:|---:|
| 70 original vector | 19,481,675 | 655.43 | 659.84 | 30,819,745,792 |
| 70 factored | 11,452,308 | 647.90 | 608.05 | 30,895,243,264 |
| 72 factored | 11,452,308 | 647.28 | 604.22 | 30,895,243,264 |
| 72 final | 9,414,522 | 647.88 | 466.51 | 30,914,117,632 |

The [second run](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/summary.csv) retains seven warm samples in each order on a secure H100 80 GB HBM3 with CUDA 13.2. The 646.76–648.48 ms interval for the last row is the observed range. Its median represents 1,545 supplied predictions/s. It includes input upload, device proof, return of the finished bytes and wait. No model setup, generation of a new response, external compression or verification enters the numerator or timing. Median model read throughput was 1.784 GB/s over [18 preparations](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/setup.csv) on the 50 GB volume including repeat hits. The independent three-worker M3 Pro reader measures after registration load, with eight retained vector reads. [Phase times](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/phases.csv) show a 182.32 to 46.77 ms change in reader range products from removing the many public transposes. The extra trace plane raises the replay reservation by 18 MiB. Trace and moment counts are now 456 and 198. Trace padding stays at 512.

The [verified prefix](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/verified.csv) falls from 10,839,335 to 8,801,299 bytes, exactly 2,036 per prediction. In the sampled vector, the application rises by 64 to 388,672 bytes and the three native openings together rise by 186 to 224,551. The resulting packet is 51.67% smaller than the original vector. Its [offline lossless sizes](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/transport.csv) are 6,350,156 bytes for whole-frame Zstandard and 3,674,679 for separated fields. Both recover the same hash. Neither codec runs on this author. The sparse lists, direction data and remaining head labels keep a length-dependent prefix. This experiment makes no privacy claim.

The original single lane changes from 11,452,618 to 9,414,403 bytes, 647.17 to 647.07 ms GPU and 607.57 to 470.17 ms reader. The paired path changes from 12,065,475 to 10,027,660 bytes, 1,167.16 to 1,168.60 ms GPU and 1,219.55 to 936.66 ms reader. These retain five and three GPU samples respectively and four reads each. They have distinct transcript assumptions.

## Verifier control

One orthogonal change computes eight sums over 128 channels once for all groups and positions. The [separate crossed reader experiment](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/column-medians.csv) measures the same packets with and without this optimization. Each vector total has eight reads over opposite orders.

| Format | Original ms | Cached ms | Original moment ms | Cached moment ms |
|---|---:|---:|---:|---:|
| Original vector | 668.24 | 494.20 | 201.25 | 30.37 |
| Factored | 611.19 | 439.96 | 192.10 | 21.43 |
| Final | 468.74 | 298.80 | 192.31 | 21.46 |

With identical caching the redesigned reader takes 39.54% less time than the baseline. Weighted lookup accounts for 146.57 ms in the optimized final case. The paired control and final reader take 989.67 and 601.86 ms with caching. Only the invariant summation enters the standalone reader. Its 60 earlier decisions including 41 rejections and the native framing and digest records match the [earlier reader](../../bench/akita-opening-chain/results/qwen3-soundness/paired/verified.csv). The [changed formats](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md) remain isolated.

## Checks and limits

All 12 distinct outputs across 76 successful replays gave the expected generation reports and verified with matching prediction digests. Cases include the one-position path, non-powers of two and ordered sampling. Seven invalid requests failed on the device. The [36 decisions](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/checked.csv) include strict rejections for mismatching requests and regenerated inconsistencies in C, N and D rejected at the terminal. All [energies](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/energies.csv) reconstructed from the reference H, registered g and s agree. The long case has maximum absolute C of 280, N of 187,778 and D of 53,892,690,401,593.

[Instrumented schedules](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/challenges.csv) match every tested history, with 16,047 elements, 5,927 ordered draws and 7,197 counted application SHAKE calls in the long vector. The [depth sweep](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/prices.csv) retains the earlier conditional peak of 10 in independent-vector mode and 26 for the worst original single lane. These checks do not discharge the remaining hash, integer, extraction or binding assumptions in the [work-factor analysis](O0312-work-factor.md).
