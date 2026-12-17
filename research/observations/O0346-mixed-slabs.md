---
id: O0346
from: [I0001, I0573, I0638, O0029, O0036, O0312, O0345, F4353, F4354, F4355, F4356, F4357, F4358, F4359, F4360, F4361, F4362, F4363, F4364, E04573, E04575, E04587, E04588, E04589, E04590, E04591]
keywords: [mixed occurrence, product tree, memory tradeoff, reader time, CUDA Graphs, H100, Qwen3-0.6B, proof size, weighted lookup]
---

# Larger trees reduce both packet length and H100 latency

The fixed Q10 once24 [request](O0345-hidden-stride.md) has 24 prompt tokens, 1001 supplied response tokens, 1024 source positions and a stop check. On one [H100 80 GB HBM3](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/machine.json) the largest trees reduce the warm single-vector proof from 836876 to 630783 bytes and from 673.98 to 598.09 ms. All 1001 predictions match. The main cost is a larger device reservation. See the [matched measurements](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/summary.csv) and [design](../intents/I0638-mixed-slabs.md).

| Profile | Family | Bytes | GPU ms | Predictions/s | Reader ms |
|---|---|---:|---:|---:|---:|
| Vector | o | 836876 | 673.98 | 1485.2 | 215.05 |
| Vector | p | 669658 | 616.72 | 1623.1 | 213.67 |
| Vector | q | 630783 | 598.09 | 1673.7 | 213.34 |
| Original | o | 837153 | 674.03 | 1485.1 | 215.08 |
| Original | p | 669746 | 616.27 | 1624.3 | 211.84 |
| Original | q | 630894 | 599.12 | 1670.8 | 212.68 |
| Paired | o | 1468120 | 1215.60 | 823.5 | 427.26 |
| Paired | p | 1133775 | 1101.31 | 908.9 | 424.05 |
| Paired | q | 1056298 | 1067.46 | 937.7 | 429.13 |

## Shared work

Old o separates seven occurrence trees. Concatenate the complete Gate, triangle and diagonal units in descending order of size. [The plan](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/../slab-plan.csv) gives three trees in p and two in q. At n=1024 the triangle spans 88, 256 and 104 heads in p and 344 and 104 in q. Each segment keeps its [offset and global head index](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/../slab-splits.csv). The reader evaluates the diagonal labels using a nine-bit local vector and one fixed high weight. The range tree count falls from eight to two and one respectively. At full height 64 additional planes of zeros cost no histogram change because the reader checks the poles and cancels their known factors.

The [shared prefix](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/slab-layout.csv) remains 205724 bytes for the long vector. All prefix bytes after the eight-byte domain agree. Range products fall from 167504 to 60192 and 39824 bytes. Weighted lookup falls from 123168 to 63360 and 44832. The complete q application suffix is 200656 bytes, followed by 224403 bytes of native opening. This accounts for the [forecast](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/../slab-forecast.csv) difference of −77 bytes. The total saving is 24.63%. The [offline Zstd result](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/transport.csv) is 555950 bytes, excluded from all device timing.

The paired one-position example falls from 807244 to 783175 bytes. On the ordered 151-target tape the change is 1019979 to 939914, and on the 1024-target tape it is 2043298 to 1631194. The last tape is an evaluation-only mismatch with a 780900-byte shared prefix. These figures reflect the same supplied tapes. The prefix still varies with the request.

## Costs and checks

The [replays](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/replays.csv) use CUDA 13.2 and driver 595.112.13. Warm time includes token upload and proof return. GPU execution covers all inference, proof computation, Fiat–Shamir and framing. Preparation, graph capture, file I/O and independent verification are excluded. Drop two calls from each nine-call vector block in forward and reversed arm orders. The 14 samples span 673.46–675.21 ms in o and 596.46–600.54 in q. Original and paired medians retain five and three calls per arm. The [setup logs](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/setup.csv) give 1.7445 GB/s median across 62 reads of 1545601024 bytes from the 50 GB network volume and 4.04745 s median for the load step.

| Family | Caps in bits | Reserved GiB | Arena high water B | Range ms | Lookup ms |
|---|---|---:|---:|---:|---:|
| o | 27, 26 | 29.33 | 14541626880 | 168.81 | 188.44 |
| p | 29, 27 | 33.83 | 19343955968 | 133.66 | 165.97 |
| q | 30, 28 | 45.83 | 32229103616 | 123.65 | 158.21 |

These reservations are measured for the vector graph, including buffers outside the arena. The [independent M3 Pro reader](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/reader-replays.csv) uses three workers after registration, eight retained samples for vectors and four per other profile. Its [lookup median](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/phases.csv) is still 82.70 ms for q. The reader ranges overlap. Larger trees alone give little reason to expect a substantial verifier gain.

All [54 proofs](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/verified.csv) across seven padded heights agree with the reference predictions and policy reports. The control packets reproduce the earlier hashes. Alternative kernel paths reproduce their family packets. There were [19 invalid requests](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/bad-requests.csv) and [226 independent negative checks](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/checked.csv). These include seven fresh inconsistent author runs with a changed pad, one altered key per kind, a nonzero vacant weight or a shifted high coordinate. None passed. For each variant all 28 enabled reader tests passed, one external test was skipped, and patch replay reproduced the full source trees.

All [draw tapes](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/challenges.csv) agree with the ledger. For the full vector the three schedules use 6209, 2599 and 1759 draws or 8091, 4481 and 3641 counted calls. The [conditional application sums](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/prices.csv) correspond to 113.92419, 115.18983 and 115.76070 bits. The peak remains ten units. [O0312](O0312-work-factor.md) gives the conditional assumptions. There is no end-to-end security, BF16-equivalence or zero-knowledge claim.

## Reproduction

Use [the commands](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md#mixed-product-trees) and [the p](../../bench/akita-opening-chain/research/qwen3-row-cost/packed.md) or [q](../../bench/akita-opening-chain/research/qwen3-row-cost/joined.md) directions. The source tree is `23134cbb6b93bbec44bd72e34b39f821d77fbd46` before staging. Both 143-file archives reproduce the [p manifest](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/packed.sha256) and [q manifest](../../bench/akita-opening-chain/results/qwen3-row-cost/run85/joined.sha256) respectively. All six extracted examples passed strict verification. The p archive has 86298870 bytes with SHA-256 `3f6cc41093f20a08e053447c5bca2b1f1b613b13aac740fbeef328f04ccd5d3d`. The q archive has 86143510 bytes with SHA-256 `1af48ad1cc586bf41c9348aec67d934be696e9e8d40807a14c8e8ef350f142cb`. Both are local research artifacts without weights or credentials.
