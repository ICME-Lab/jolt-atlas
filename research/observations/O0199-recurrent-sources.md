---
id: O0199
from: [I0392, I0472, I0475, I0482, I0483, I0484, F3258, F3293, F3300, F3312, F3313, F3314, F3315, O0132, O0188, O0196, E03459, E03460, E03461, E03466]
keywords: [Akita, Gated DeltaNet, weak opening, signed source, prefix extraction, response cap, sparse overflow]
---

# A 19-bit code fits six recurrent layouts and the available synthetic values

Price 4096 simultaneous value channels per time and layer in the 24- and 30-layer recurrent parts of the [hybrid configurations](O0132-qwen-targets.md). Use a single signed group with four polynomials per layer, dimensions 19, 22 and 24 for T=128,1024,4096, one chunk and opening basis log 3. Each of the [60 root schedules](../../bench/akita-opening-chain/results/recurrent-sources/profiles.csv) round-tripped via validated deserialization, used subring coefficient packing and admitted the honest centered range. The [arithmetic test](../intents/I0484-recurrent-sources.md) passed all six layouts at each width 16 through 19, three at 20, one at 21, and none at 22 through 25. Using the earlier uniform cap would have retained one of the six at 19.

| Recurrent layers | T | 19-bit B | κ | Root length | Estimated payload in bytes |
|---|---:|---:|---:|---:|---:|
| 24 | 128 | 4328767359 | 62 | 10198912 | 78994 |
| 24 | 1024 | 2290577135 | 102 | 32708224 | 79343 |
| 24 | 4096 | 2149579775 | 102 | 66285184 | 79575 |
| 30 | 128 | 4328767359 | 62 | 11550592 | 78994 |
| 30 | 1024 | 1108343775 | 62 | 34583936 | 79459 |
| 30 | 4096 | 2149579775 | 62 | 83212672 | 79692 |

At 1024 the selected 16-bit and 19-bit roots have identical estimated lengths and payloads within each model. This does not imply equal witness storage, commitment times or work for the application. At 4096 the 30-layer 16-bit root length is 62241152.

The [earlier synthetic trajectories](../../bench/akita-opening-chain/results/prime-innovation/integer.csv) reached maximum absolute innovation codes 16112, 64448 and 257792 at gains 1, 4 and 16. Corresponding query peaks were 8176, 32704 and 130816. All fit signed 19 bits. The [actual directions](O0196-prime-innovation.md) used coordinate keys, including repeated-key cases, and synthetic values. Neither a distribution of inference activations nor a universal range limit follows. Retain an authenticated overflow path for other inputs.

The [planner](../../bench/akita-opening-chain/research/recurrent-sources/README.md) uses a particular choice of basis, policy and group shape. A negative margin only rules out the stated sufficient test at these bounds. No recurrent model file, GPU run, transcript, registration, list bytes or end-to-end quality measurement enters these numbers.
