---
id: O0319
from: [I0613, O0029, O0036, O0309, O0312, O0316, O0317, F4159, F4160, F4161, F4162, F4163, F4164, F4165, F4166, F4167, F4168, F4169, E04359, E04361, E04362, E04364, E04365, E04368]
keywords: [CUDA Graphs, H100, Qwen3-0.6B, RMS normalization, centered attention, verifier time, proof size, independent vectors, SHAKE, exact interval, transport]
---

# Moving row checks into the Qwen3 device proof

## Matched result

The [old public-data question](O0316-public-prefix.md) changes once the three native stacks and their ragged range trees already exist. The combined protocol drops 7,840 bytes per live position and shortens one tree at 1,024 positions. The independent-vector experiment uses a 24-token prompt with 1,001 supplied predictions and all 1,024 live positions. Every arm has the same registered model, integer semantics, policy, three openings and output IDs. [Reproduction and patches](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md) are isolated from the release.

| Cumulative change | Raw bytes | Transport bytes | H100 ms | Predictions/s | Reader ms |
|---|---:|---:|---:|---:|---:|
| Existing vector | 19,481,675 | 7,663,901 | 655.43 | 1,527 | 659.84 |
| Center attention | 14,894,333 | 6,513,802 | 657.90 | 1,522 | 674.43 |
| Add head intervals | 11,452,227 | 5,238,658 | 649.35 | 1,542 | 648.99 |
| Factor four tag arrays | 11,452,308 | 5,238,739 | 647.90 | 1,545 | 608.05 |

[Hot medians](../../bench/akita-opening-chain/results/qwen3-row-cost/run70/summary.csv) use one H100 80 GB HBM3, CUDA 13.2, two opposite orders with two discarded warmups and seven retained samples per order. GPU time includes token upload, all graph work, retrieval and the final wait. Application data and opening proofs are formed on the GPU. The independent reader used three workers on an Apple M3 Pro, four retained reads after one warmup per order. The timer covers verification after loading the registration. This is one host and one workload. The 1.45 ms difference between the last two GPU medians is small relative to the observed ranges. [Offline lossless transport](../../bench/akita-opening-chain/results/qwen3-row-cost/run70/transport.csv) recovers every byte and digest. Neither timed path includes this extra codec.

The original single lane moved from 19,481,979 bytes, 657.19 ms and 665.0 ms to 11,452,618 bytes, 648.12 ms and 611.2 ms. The two-lane form shares its prefix and keeps both suffixes. It moved from 20,095,966 bytes, 1,186.46 ms and 1,329.1 ms to 12,065,475 bytes, 1,174.04 ms and 1,222.5 ms. The GPU sample counts here are five and three respectively. Four warm reader samples per format were retained. The original and paired paths are separate controls.

## Cost of less public information

- [Centering](../Akita/CenteredMass.lean) places 448 shifts and the two slack values in two additional trace planes and two range planes. The 4,480 bytes per position vanish. Active range width 1,021 becomes 1,023. Both round to 1,024. There is still work to transpose the weighted products.
- [Intervals](../Akita/ProjectedBin.lean) replace each of 672 eight-byte energies by a three-byte occupied cell. The band and step stay public. The high words are committed and the two low words are virtual. Moving their energy difference into the existing moment proof removes 688,128 random elements. A [single rotation guard](../Akita/RotationGuard.lean) frees 84 planes, giving 943 active range planes rounded to 960 at this length. Through 512 positions the padded width remains 1,024. The 455 active trace planes still pad to 512. The long application changes from 389,808 to 388,608 bytes. Native proofs vary slightly.
- [Factoring](../Akita/FactoredRows.lean) changes the jump, exact score, mass and direction tags. [Instrumented reads](../../bench/akita-opening-chain/results/qwen3-row-cost/run70/challenges.csv) count 2,055,813, 1,367,657 and 18,068 sampled elements for baseline, interval and factored. The last still uses 5,929 ordered application draws, with 7,453 counted SHAKE invocations including bulk calls. The expanded tables on the author remain. The new proof has the same application length as the interval control.
- The [phase medians](../../bench/akita-opening-chain/results/qwen3-row-cost/run70/phases.csv) explain the directions. Device range work falls from 165.00 to 157.02 ms. Device return falls from 0.40 to 0.24 ms. Reader row parsing goes from 27.18 to 13.16 ms. Reader weighted lookup goes from 157.72 through 169.68 at interval to 143.36 ms at factored. Trace reduction moves from 33.50 to 22.26 ms. Medians of phases need not sum to a wall median. Peak reported reservation at replay rises by 72 MiB to 30,895,243,264 bytes. [Setup](../../bench/akita-opening-chain/results/qwen3-row-cost/run70/setup.csv) read 1,545,601,024 bytes from the mounted volume at median 1.641 GB/s over 35 preparations, including repeated reads. The first read was 0.629 GB/s.

## Scope

The [26 distinct outputs](../../bench/akita-opening-chain/results/qwen3-row-cost/run70/verified.csv) across 152 good replays included the direct band, short non-powers of two, top twenty and a split at 513. The [88 reader decisions](../../bench/akita-opening-chain/results/qwen3-row-cost/run70/checked.csv) include valid evaluations with mismatching supplied tokens, explicit strict rejections, invalid substitutions, crossed format domains, modified components and six regenerated inconsistent witnesses. The mismatches never count as generated. The author separately refused 19 invalid requests. This exercises the implementation on the stated inputs. It does not prove implementation equivalence.

[Repricing](../../bench/akita-opening-chain/results/qwen3-row-cost/run70/prices.csv) all 56 depth pairs per projection and protocol retains a peak of 10 ideal field units at the stack for independent vectors. Factored original equality reaches 26 instead of 25 at a single target with maximum source depth. The [conditional work model](O0312-work-factor.md) still needs the actual hash schedule, integer semantics, binding and extraction assumptions closed before any end-to-end claim.

The exact absolute savings grow linearly with live positions. The remaining prefix is still 10,839,335 bytes. Its largest remaining fields include the final hidden rows, sparse corrections and head labels. Lowering the slope and eliminating it are different research goals.
