---
id: O0233
from: [I0001, I0160, I0162, I0507, I0517, I0518, F0792, F0810, F3481, F3482, F3483, F3484, O0024, O0026, O0232, E03649, E03652, E03653, E03656, E03657, E03659, E03662]
keywords: [time Gram, short products, channel projection, identical transcript, signed Akita, RMSNorm, time sumcheck]
---

# Four-row integer contractions reproduce all 48 native packets

For each input and mode in the [isolated normalization experiment](O0232-centered-normalization.md), alternate the two writer orders in four pairs. Use the same binary for both writers and the pre-change reader as a separate process. All 96 reader calls accepted. Within every pair the SHA-256 digests of all five frames and the entire packet matched. The timing scope, public boundary, machine and thread limits are unchanged. Dense stores six full extension values per cell. Gram uses [four physical time positions](../intents/I0518-lane-gram.md) per short contraction and restores ordinary coefficients only after the low time rounds.

| Case | Mode | Dense author s | Gram author s | Dense time and channel s | Gram time and channel s | Gram RSS GiB |
|---|---|---:|---:|---:|---:|---:|
| p54 | Legacy | 0.800 | 0.696 | 0.132 | 0.034 | 0.71 |
| | Centered | 0.694 | 0.596 | 0.132 | 0.034 | 0.46 |
| | Single | 0.561 | 0.453 | 0.134 | 0.030 | 0.30 |
| p216 | Legacy | 2.137 | 1.798 | 0.465 | 0.125 | 2.46 |
| | Centered | 1.710 | 1.372 | 0.463 | 0.123 | 1.39 |
| | Single | 1.644 | 1.287 | 0.465 | 0.107 | 0.78 |
| p1001 | Legacy | 7.786 | 6.589 | 1.712 | 0.503 | 9.39 |
| | Centered | 5.935 | 4.772 | 1.703 | 0.496 | 5.14 |
| | Single | 4.666 | 3.430 | 1.698 | 0.428 | 2.76 |
| wiki23 | Legacy | 7.734 | 6.604 | 1.709 | 0.507 | 9.39 |
| | Centered | 5.945 | 4.774 | 1.708 | 0.499 | 5.14 |
| | Single | 4.671 | 3.438 | 1.700 | 0.430 | 2.76 |

Entries are medians. On p1001 the paired author ratios of Gram to dense run from 0.836 to 0.858 in legacy, 0.800 to 0.807 in centered and 0.735 to 0.736 in single. With both writers using the improvement, the original arithmetic takes about 27.6 percent less time in centered than legacy. The third arm on the same X saves 48.0 percent against legacy with changed Y. Its remaining preparation, product and opening cost about 1.034, 0.828 and 0.509 seconds separately. Memory in legacy remains dominated by the large product.

Reader and wire tradeoffs between modes persist. At p1001 the Gram proofs take 24.5, 37.1 and 46.0 ms to check, with 834601, 954582 and 967355 packet bytes. Adding independent medians need not reproduce the median of a sum. A mode's measurements cover 57 normalizations on the supplied complete histories. No saving on other layers, other hardware or changed task accuracy follows from this comparison.

See the [method](../../bench/akita-opening-chain/research/lane-gram/README.md), [frame checks](../../bench/akita-opening-chain/results/lane-gram/pairs.csv), [raw clocks and digests](../../bench/akita-opening-chain/results/lane-gram/trials.csv) and [paired ratios](../../bench/akita-opening-chain/results/lane-gram/summary.csv).
