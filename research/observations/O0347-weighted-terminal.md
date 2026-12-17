---
id: O0347
from: [I0001, I0575, I0639, I0640, O0018, O0029, O0036, O0312, O0346, F4365, F4366, F4367, F4368, F4369, F4370, F4371, F4372, F4373, F4374, F4375, F4376, F4377, F4378, F4379, F4380, F4381, F4382, F4383, F4384, F4385, F4386, F4387, F4388, F4389, F4390, E04598, E04599, E04600, E04601, E04603, E04608, E04610, E04611]
keywords: [Qwen3-0.6B, H100, verifier time, proof size, weighted reduction, matrix terminal, delayed summand, CUDA Graphs, affine projection, two poles]
---

# Two delayed sums bring a 1001-prediction vector proof to 526929 bytes

[Run 86](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/summary.csv) compares the [joined trees](O0346-mixed-slabs.md) q, [weighted rounds](../intents/I0639-weighted-device.md) r and [contracted terminal](../intents/I0640-matrix-terminal.md) s on one H100 80 GB HBM3. Use the same Q10 once24 registration with a fixed 24-token prompt, 1001 given response tokens, 1024 source positions and a stopping check. All three match every required prediction. The new single-vector proof saves 16.46% against q and 97.30% against [the older 19481675 bytes](O0319-row-cost.md) across leases.

| Profile | Family | Bytes | GPU ms | Predictions/s | Reader ms |
|---|---|---:|---:|---:|---:|
| Vector | q | 630783 | 598.12 | 1673.6 | 212.87 |
| Vector | r | 605983 | 594.47 | 1683.9 | 212.49 |
| Vector | s | 526929 | 593.46 | 1686.7 | 214.05 |
| Original | q | 630894 | 598.57 | 1672.3 | 211.96 |
| Original | r | 605671 | 594.83 | 1682.8 | 211.49 |
| Original | s | 526638 | 593.09 | 1687.8 | 212.72 |
| Paired | q | 1056298 | 1066.31 | 938.8 | 426.40 |
| Paired | r | 1005845 | 1057.70 | 946.4 | 424.90 |
| Paired | s | 847888 | 1054.73 | 949.1 | 428.56 |

## What remains

Each long vector has 205724 [prefix bytes](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/reader-phases.csv), including 174084 row and Gate bytes and 31348 vocabulary bytes. The first word identifies the new family. Every other byte agrees. Reusing the first curvature and the chosen weighted endpoint reduces range from 39824 to 27648 bytes and lookup from 44832 to 31856. At the matrix terminal eight quadratic rounds on 140 padded products and one bound right operand replace the redundant 4950 fields. The 643 linear terms acquire weight 255 and the 56 delayed Value inputs acquire weight 1023 at the second point, in both cases the all-ones index. All 737 physical matrix values remain. The section falls from 91968 to 13040 bytes. The [application suffixes](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/challenges.csv) are 200656, 175504 and 96576 bytes. Native opening lengths are 224403, 224755 and 224629 respectively. All 36 [comparisons](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/weighted-layout.csv) agree with the [forecast](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/../weighted-forecast.csv) after accounting for native bytes.

The [one-position pair](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/verified.csv) falls from 783175 to 600384 bytes. The 151-target ordered pair falls from 939914 to 747674. The 1024-target evaluation-only mismatch still costs 1423139 bytes, with 780900 public prefix bytes. A fixed reduction of the suffix does not control the cost of ambiguous rankings. [Offline transport](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/transport.csv) compresses the long s vector to 483573 bytes as a single Zstandard stream or 453925 as separate prefix channels. Neither is part of the on-device path.

## Timing

The [warm replays](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/replays.csv) include transfers, graph launches, inference, full proof arithmetic, Fiat–Shamir, framing, return and completion. The host supplies the tokens and controls the graphs. Preparation, capture, file writes and reading the proof are separate. Drop two calls per block before taking medians. Reversing vector order gives 14 retained samples per family. Original and paired retain five and three. Vector ranges are 595.12–600.09, 594.18–595.56 and 593.05–593.98 ms. All reserve 49209671680 bytes. The [phase medians](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/phases.csv) give 14.04, 14.09 and 12.57 ms for the matrix phase. The modest overall change needs replication to establish its size across machines.

The [standalone M3 Pro reader](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/reader-replays.csv) uses three workers with a loaded registration. Drop one read in each order and retain eight vector reads and four per other profile. The longest s vector has 83.43 ms in weighted lookup and 10.56 ms in the matrix phase. The reader timing ranges overlap. With [CUDA 13.2 and driver 595.112.07](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/machine.json) the [69 preparations](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/setup.csv) each read 1545601024 weight bytes from the 50 GB volume. Measured rates include repeated reads and range from 1.517 to 1.732 GB/s with median 1.625. Median load took 4.17433 s.

## Validation and limits

The [device](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/bad-requests.csv) rejected all 19 malformed requests. The [independent readers](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/checked.csv) accepted 54 and rejected 268 tests across seven heights. The 18 q digests match run 85. A separate executable [injected fourteen inconsistencies](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/inconsistent.csv) before challenge regeneration. The driver asserted at the end because one did not produce a packet. Changing the physical evaluation at tile 726 yielded [zero bytes and status 34](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/contracted-fault50.log). That is the model opening guard. The guard combines several failure reasons and the exact subcondition is unknown. Only the other thirteen reached the reader. Six failed at the weighted terminal and seven at the final sumcheck. Corrupting the serialized physical tile after proving was also tested separately.

All instrumented [challenge frames](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/challenges.csv) match. The three vector arms have 1759, 1758 and 1766 draws or 3641, 3640 and 3343 modeled calls. The [conditional application sums](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/prices.csv) give 115.76070, 116.28447 and 116.27762 bits for the largest vector and the peak charge remains ten units. These retain the [earlier assumptions](O0312-work-factor.md). No full security level, general quality result, zero knowledge or BF16 equivalence follows from this comparison.

## Reproduction

Follow [the commands](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md#weighted-rounds-and-matrix-contraction) for the [weighted](../../bench/akita-opening-chain/research/qwen3-row-cost/weighted.md) and [contracted](../../bench/akita-opening-chain/research/qwen3-row-cost/contracted.md) variants on source tree `23134cbb6b93bbec44bd72e34b39f821d77fbd46`. The two local kits have 143 files each. The [r manifest](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/weighted.sha256) corresponds to 86044429 archive bytes with SHA-256 `fd165c988782abf17f9a3225645e73f32f5233b89f72fd7b61ebac054941f692` and the [s manifest](../../bench/akita-opening-chain/results/qwen3-row-cost/run86/contracted.sha256) to 85856807 bytes with SHA-256 `691873a6e5ae2b7e3a3ef61ba408ef6785bcf85a43b2b3d8afe5b56155f0acc7`. All six extracted strict examples verified. Neither kit contains weights or credentials.
