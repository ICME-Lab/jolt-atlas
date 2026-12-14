---
id: O0044
from: [I0127, I0171, I0173, I0174, I0175, I0176, I0177, I0178, O0037, O0038, O0039]
keywords: [Qwen3-0.6B, verifier footprint, setup pages, linear forms, terminal evaluation, coefficient runs, public verification, peak memory]
---

# Two independent allocations limited the verifier

The Q10 `joined` packet for p1001 contains 1,001 greedy predictions at 1,024 positions. All comparisons read the same public files in fresh processes. The table gives the wall time and the physical footprint medians on an Apple M3 Pro. Each setting occupied each of the four positions in the run order once. Audits were excluded. The two blocks used separate builds and control runs.

| Block | Public matrix | Attention coefficients | Model digit coefficients | Seconds | Peak B |
|---|---|---|---|---:|---:|
| [First](../../bench/akita-opening-chain/results/terminal-weights/medians.csv) | Full | Fold | Fold | 0.42 | 624,700,128 |
| First | Prefix | Fold | Fold | 0.41 | 358,607,296 |
| First | Full | Terminal | Fold | 0.34 | 600,426,752 |
| First | Prefix | Terminal | Fold | 0.34 | 358,951,520 |
| [Second](../../bench/akita-opening-chain/results/public-pages/medians.csv) | Direct prefix | Terminal | Fold | 0.34 | 355,330,496 |
| Second | Direct prefix | Terminal | Terminal | 0.265 | 350,881,696 |
| Second | Pages | Terminal | Fold | 0.35 | 270,394,528 |
| Second | Pages | Terminal | Terminal | 0.27 | 63,104,000 |

The [seven claims](../../bench/akita-opening-chain/results/public-pages/claims.csv) in the last opening used 45,867,264 field samples from pages, versus 41,091,072 entries in the [direct prefix](../../bench/akita-opening-chain/results/public-pages/reader.csv). Pages reduced retained memory and repeated part of the derivation. A materialized digit array still caused a peak even with pages. The direct prefix caused a peak even after replacing the array. Terminal digit evaluation used 485 runs and 151 distinct carry vectors here.

[The measurement harness](../../bench/akita-opening-chain/research/causal/page_times.py) also checked the ordered claim values for [split](../../bench/akita-opening-chain/results/public-pages/split/claims.csv), [wide](../../bench/akita-opening-chain/results/public-pages/wide/claims.csv) and [wideall](../../bench/akita-opening-chain/results/public-pages/wideall/claims.csv). There were eight requests per format. Every packet was verified with pinned Akita as well. The [seeded constructor](../../bench/akita-opening-chain/research/causal/pages.py) modifies an isolated Akita build and applies to the last opening only. Times include file reading and setup. This experiment does not bound costs for arbitrary catalogs, other hardware or other context lengths.
