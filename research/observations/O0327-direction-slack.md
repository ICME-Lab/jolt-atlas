---
id: O0327
from: [I0620, O0036, O0312, O0316, O0319, O0322, O0326, F4231, F4232, F4234, F4235, F4236, F4237, F4238, F4239, F4240, E04427, E04432, E04434, E04435, E04439, E04440, E04441]
keywords: [GPU proving, Qwen3-0.6B, discrete radius, hidden moments, predecessor, normalization, H100, direction slack, proof size, verifier time]
---

# Removing both residual moments with the existing head products

[The earlier Q10 test](O0036-reciprocals.md) removed 57 pairs of energies and reciprocals per position from a different integer rule. In the [current experimental packet](O0326-hidden-heads.md) the 57 pairs are the rounded direction energy and its mixed product with the error. The new test also shortens the registered divisor code. It leaves the exact rounding, ladder, sparse predecessor correction and inference unchanged. The band, stride, wide digits and corrections are still visible.

## Identical histories and paired order

One secure H100 80 GB HBM3 under CUDA 13.2 processed the original 24-token prompt, 1,024 positions and 1,001 supplied predictions. All predictions matched. In [run 76](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/summary.csv) each vector block has two warmups and seven measured replays per order. The second order reverses the first. Each [reader sweep](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/reader-replays.csv) uses three workers on the M3 Pro after registration, four measured vectors per order.

| One vector lane | Bytes | H100 median ms | H100 range ms | Predictions/s | Reader median ms | Reader range ms |
|---|---:|---:|---:|---:|---:|---:|
| Hidden heads | 4,529,727 | 654.85 | 654.17–656.15 | 1,529 | 206.88 | 204.98–209.12 |
| Packed directions | 3,479,110 | 654.47 | 653.18–655.73 | 1,529 | 209.22 | 205.45–211.54 |

Both reserve 29,734 MiB including persistent data. [GPU times](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/replays.csv) include token upload, device graph, complete packet return and wait. There is no CPU proof calculation during replay. The measurements support a 23.19% reduction in bytes at comparable device time. The [phase medians](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/phases.csv) for reading the public row data move from 2.95 to 2.41 ms, and for the verifier's joint product check from 31.41 to 34.24 ms. Device return moves from 0.099 to 0.078 ms. There were 31 [preparations](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/setup.csv) with 1,545,601,024 weight bytes each on a 50 GB network volume. The first read was 0.292 GB/s. The median including repeat hits was 1.611 GB/s, load time 4.210 s. Graph capture in the four vector blocks was 0.103–0.110 s. Setup, verification and lossless transport are separate costs.

The paired proof takes 5,143,990 and 4,093,050 bytes respectively, 1,179.52 and 1,180.04 ms on the GPU, 414.91 and 418.52 ms in the reader. Each proof shares its public data across the two lanes. Under ordered top-twenty sampling the 151-prediction packed proof reproduces all predictions in 1,779,353 bytes with two lanes. The 1,024-target top-twenty evaluation has a deliberately mismatching response. It takes 5,141,896 bytes and fails strict checking.

## What remains

The [58,368 directions](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/directions.csv) use 212,025 bytes including 36 wide records and one nonempty correction. The decrease is 18 times the number of rows less one count byte for each nonempty correction. [Word membership and crossing](../Akita/DirectionSlack.lean) use 14 words, ten in the first unused strip and four in the second. The [four additional left factors](../Akita/SlackFold.lean) share each of the first four existing head products on disjoint channels. The range layout still uses 959 planes, the trace 470 and the joint reduction 205 pairs. All application sizes agree, including 389,344 bytes on the long vector. The first native suffix there rises by six bytes to 224,549.

| Component of the packed vector | Bytes |
|---|---:|
| Header, directions and selected QKV list | 244,757 |
| Two final energies, projection steps and exact leaders | 25,025 |
| Distinct gate tails and count | 1,177,236 |
| Vocabulary high edits, tile counts and exact outsiders | 1,155,799 |
| Range counts and trace root | 262,400 |
| Application and native suffix | 613,893 |
| Total | 3,479,110 |

See [the verified splits](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/verified.csv), [column checks](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/columns.csv) and [original lists](../../bench/akita-opening-chain/results/qwen3-packet/sizes.csv). The reader compares the trailing gate and vocabulary lists byte for byte. The prefix is 2,865,217 bytes. The whole packet is 82.14% smaller than [the original 19,481,675-byte vector](O0319-row-cost.md) on another lease. Its GPU median there was 655.43 ms. The old [optimized reader](O0322-rational-runs.md) on that packet took 429.99 ms. The cross-lease comparison cannot resolve small speed differences. The [offline separated encoding](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/transport.csv) recovers the new packet from 1,469,331 bytes. Those compressed bytes include the original signed and wide data. The host compressor is outside the GPU graph.

## Coverage

The [host checker](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/bands.csv) iterates over all 839,077 allowed ladder points for both radii. The 5,034,458 synthetic rows target the upper, strict lower and corrected boundaries. Some are scalar tests without any asserted state preimage. [All 18 earlier histories](../../bench/akita-opening-chain/results/qwen3-packet/direction-slack.csv) separately satisfy the word bounds.

The [69 reader decisions](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/checked.csv) include 14 ordinary packets, 11 independently regenerated disagreements and 44 other negative controls. Both changes to the shifted J digits were exercised on the long nonempty jump. All 85 ordinary replays match their expected reports, including alternate schedules and sparse inputs. Seven device input errors return no proof. The [14 observed schedules](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/challenges.csv) match the ledger. The long vector has 20,879 elements and 7,801 counted application calls. Over [56 depth pairs per interface](../../bench/akita-opening-chain/results/qwen3-row-cost/run76/prices.csv) the conditional peak stays 10 in vector mode and at most 26 in the original mode. The [work-factor analysis](O0312-work-factor.md) still requires extraction, binding, hash and integer arguments. These [experimental patches](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md) do not change the release protocol.
