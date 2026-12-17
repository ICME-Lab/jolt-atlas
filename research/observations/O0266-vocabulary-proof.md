---
id: O0266
from: [I0559, I0560, I0563, I0564, I0565, F3816, F3817, F3818, F3819, F3820, F3821, F3822, O0261, O0264, O0265, E03983, E03987]
keywords: [Qwen3-0.6B, Akita, signed model opening, ordered prefix, sampled decision, two poles, vocabulary, triangular number, dyadic]
---

# One native model opening covers the public readout for all supplied positions

For each [once24 replay](O0261-connected-claim.md) take the signed final directions H as public input along with every prompt and supplied response token. Give the author only proposed prefix IDs and caps in addition to the public data and registered weights. Recompute raw leaders, all coarse scores and every required exact exception. Use [I0565](../intents/I0565-vocabulary-proof.md) with two comparison poles, one joint row point and one native opening for 149 signed columns. A new process with the pinned registration and no model file in its working directory reads the packet and verifies it. Check the binary64 sampler and noise at every position after acceptance.

All 256 [panel pairs](../../bench/akita-opening-chain/results/vocabulary-proof/panel.csv) passed. Each method recovered the same 27,149 leaders and every decision digest and first mismatch from the independent replay. Of 17,375 predictions, 162 disagree with the supplied response. Three requests reproduce the full response. The remaining 61 still have a valid evaluation on the supplied history. These tests start at H. They establish neither a link from tokens to H nor a checkpoint conversion proof.

The following entries sum the 64 complete requests on Apple silicon with four Rayon threads. The native packet includes the commitment, all high words, sparse data, reduction, histogram, proof and framing. It excludes the public request and registered metadata. Multiply the number of targets by 4096 for just the H bytes. The 305,920-byte metadata and 256-byte model commitment enter the [registration](../../bench/akita-opening-chain/results/vocabulary-proof/registration.csv).

| Method | Padded low words | Mask bytes | Packet bytes | Author s | Product s | Joint sumcheck s | Opening s | Reader s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct 786432 | 2749628416 | 1090938 | 34677190 | 107.23 | 37.56 | 0.77 | 36.84 | 3.36 |
| Dyadic 524288 | 108658688 | 174372839 | 197538478 | 116.69 | 1.86 | 44.03 | 36.74 | 5.26 |
| Fixed 32 full | 112214016 | 272385415 | 295549463 | 121.80 | 1.92 | 44.38 | 36.75 | 6.99 |
| Fixed 32 affine | 112214016 | 225776682 | 248944712 | 123.20 | 1.92 | 44.67 | 36.91 | 6.83 |

Both fixed methods use 524288. Dyadic uses 79,381,467 low words before padding. Its high words and branch flags dominate transmission. Reducing the product size by itself missed a large cost in the quadratic score relation. The direct choice of scale matters. On the 512-target request alone the matched 524288 direct control sent 64,044,711 bytes versus 721,883 at 786432 and 5,419,299 for the dyadic layout. Both direct methods check 78,118,912 padded lows. The large increase comes from reporting many positive displacements.

All [144 rotated pairs](../../bench/akita-opening-chain/results/vocabulary-proof/rotation.csv) passed at 112, 151, 271 and 512 targets, each of the six modes once at every position. The four [base controls](../../bench/akita-opening-chain/results/vocabulary-proof/controls.csv) passed. Across all 404 acceptances the digest of the entire packet was constant for each of 264 distinct request and mode pairs. All [56 changed or inconsistent controls](../../bench/akita-opening-chain/results/vocabulary-proof/checks.csv) failed.

[Reproduction and boundaries](../../bench/akita-opening-chain/research/vocabulary-proof/README.md), [inputs](../../bench/akita-opening-chain/results/vocabulary-proof/sources.csv), [summary](../../bench/akita-opening-chain/results/vocabulary-proof/summary.csv) and [axiom audit](../../bench/akita-opening-chain/results/vocabulary-proof/axioms.log) separate arithmetic, preparation, warm timings, cold loads and policy replay. The CPU measurements identify the work to price on a GPU. They provide no production ranking or full security result.
