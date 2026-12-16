---
id: O0170
from: [I0001, I0432, I0443, I0444, O0154, O0169, E03089, E03131, E03143, E03149, E03152, E03153, E03154]
keywords: [SwiGLU, feed forward, deferred rounding, diagonal scaling, Qwen3, quality, teacher forcing, activation distribution, dictionary]
---

# Removing two rounding operations has a small conditional effect on this panel

Use all [64 fixed requests](../../bench/akita-opening-chain/results/answer-proof/fixed.csv) from the BF16 stream, with 22956 input positions and 17375 supplied response targets. Include the stop token when present. No acceptance filter. The [procedures](../../bench/akita-opening-chain/research/swiglu-quality/README.md) run separate trajectories from the same original Qwen3-0.6B checkpoint and use the same g26 attention outside the BF16 reference. The five variants beginning with v use [folded gains](O0169-virtual-mlp.md). The s controls keep the same scales with separately rounded intermediates. Compare conditional distributions at the same prefixes. A match to a reference token does not establish that it would be sampled.

| Arithmetic | KL from BF16 | Supplied NLL | Target is top | Top changed | High-margin changes |
|---|---:|---:|---:|---:|---:|
| BF16 | 0 | 0.155036 | 16517 | 0 | 0 |
| g26 | 0.001409 | 0.156357 | 16531 | 169 | 0 |
| g26 with two rounds deferred | 0.001418 | 0.156313 | 16538 | 172 | 0 |
| v15 | 0.002254 | 0.155648 | 16517 | 219 | 2 |
| v16 | 0.001980 | 0.155438 | 16536 | 203 | 1 |
| s16 | 0.002055 | 0.155532 | 16538 | 196 | 1 |
| v17 | 0.001973 | 0.155242 | 16545 | 193 | 1 |
| s17 | 0.001937 | 0.155184 | 16535 | 205 | 0 |
| v18 | 0.001915 | 0.155540 | 16530 | 199 | 0 |
| v20 | 0.001841 | 0.155318 | 16530 | 195 | 0 |

[Whole-request bootstrap](../../bench/akita-opening-chain/results/swiglu-quality/paired.csv), 30000 paired draws, seed 3111. Deferral alone changes KL by +0.0000092 [−0.0000553,+0.0000872]. At the primary v16 scale the difference vs s16 is −0.0000750 [−0.0001550,+0.0000049]. The difference between v16 and g26 is +0.0005711 [+0.0004749,+0.0006717]. At the same time v16 has a lower supplied-token loss than g26 by 0.0009191 [0.0001817,0.0016442]. Of 15352 targets with BF16 logit margin at least one, v16 changes one first choice. The [per-request records](../../bench/akita-opening-chain/results/swiglu-quality/items.csv) include hashes for decisions and v16 public input/output bindings.

## Address space

Across 1974583296 positions in 28 layers v16 exceeds the positive cap at 5054 positions. Its [raw address and value maxima](../../bench/akita-opening-chain/results/swiglu-quality/summary.csv) reach 17007955 for Gate, 199284893 for Up, 2195010912256 for the product and 5135786 for the output. The largest per-request distinct count is 1023061. The 17-bit attention gap test has no failures in these trajectories.

| Table | Central radius | Signed exceptions allowed | Needed at peak | Failed requests |
|---|---:|---:|---:|---:|
| 2^19 | 229376 | 65536 | 564344 | 64 |
| 2^20 | 458752 | 131072 | 183711 | 22 |
| 2^20 with more exceptions | 229376 | 589824 | 564344 | 0 |
| 2^21 | 917504 | 262144 | 19689 | 0 |

A fixed 2^20 table can fit either poorly or well depending on the allocation. A sorted list of 32-bit exceptional keys averages 1851976.3125 bytes with the larger exception region versus 47209.5625 bytes for 2^21. The v20 profile has a slightly smaller conditional KL but none of its requests fit the tried 7/8-dense geometries through 2^23. Table-size selection follows the distribution observed here. New requests may need an explicit fallback. This evidence measures conditional behavior and eligibility of a stage. It does not measure proving time, complete inference soundness or task accuracy.
