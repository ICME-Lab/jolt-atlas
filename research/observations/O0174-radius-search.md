---
id: O0174
from: [I0446, I0449, I0452, F3039, F3040, F3045, F3046, F3058, F3065, F3081, F3082, F3083, F3084, F3085, F3086, F3087, E03194, E03196, E03197, E03210]
keywords: [RMS normalization, integer crossing, Gated DeltaNet, sorted events, host latency, binary search, signed ties]
---

# A short bracket helped on every panel and sorting helped most on structured rows

The [proposed normalized read](../intents/I0446-radius-crossing.md) needs a crossing of an integer energy threshold. Compare three host algorithms for the same time index and all 129 signed outputs. The reference binary search locates a uniform divisor row, then scans 129 coordinates once. A second version first restricts the search to the [proved interval](../intents/I0452-radius-search.md). The third sorts the squared-energy increments within that interval.

Use six deterministic synthetic panels of 4,096 rows each, with an integral stabilizer in the last coordinate. Rows with zero live inputs still include the stabilizer. The tied panel alternates signs. Each outlier row has one near-limit coordinate. The plateau panel forces a jump from zero after exact energy. These are constructed cases within the integer envelope. No checkpoint enters the comparison.

For all 24,576 rows the three time indices and full signed vectors agree. The [checks](../../bench/akita-opening-chain/results/radius-search/checks.csv) include the adjacent energy inequality, the signed rounding intervals and, when needed, the narrowed pivot witness. The direct deadline and rounded code predicates agree for 834,156 further probes near half thresholds. Every plateau row had an exact crossing and a zero pivot. The tied panel had 54 exact crossings. All other panels had none.

| Live coordinates | Mean jumps | Maximum | Original binary, µs | Bracketed binary, µs | Sorted, µs |
|---|---:|---:|---:|---:|---:|
| All zero | 13.04 | 15 | 3.063 | 1.253 | 0.358 |
| One variable | 13.22 | 19 | 2.518 | 1.659 | 0.363 |
| Alternating ties | 207.00 | 261 | 3.010 | 1.955 | 1.194 |
| Dense | 127.12 | 148 | 2.961 | 1.966 | 2.884 |
| Outlier | 13.58 | 18 | 2.486 | 1.837 | 0.374 |
| Exact plateau | 21.00 | 21 | 2.878 | 1.161 | 0.409 |

Entries are median per-vector times over nine rotations of the three methods on an Apple M3 Pro. Include a common checksum over the time and all codes. All rotations of a given panel returned the same digest. The [bracketed method](../../bench/akita-opening-chain/results/radius-search/summary.csv) beat the long search in all 54 matched comparisons. Sorting won five panels yet lost to the short binary search on dense data. The number of jumps alone misses the effect of their order. Repeated rotations share their input and machine.

Use the short binary search as a simple host control on unknown dense inputs. Decide whether to select a schedule only after measuring the actual distribution. This comparison concerns the cost of finding a witness. It establishes no inference-quality result, GPU latency or change in Akita proof time.

[Method and reproduction](../../bench/akita-opening-chain/research/radius-search/README.md) and [raw times](../../bench/akita-opening-chain/results/radius-search/time.csv).
