---
id: O0114
from: [I0271, I0123, I0124, I0127, F0218, F0223, F0224, E02211]
keywords: [Qwen3-0.6B, 21-cell panels, signed gate, exact product, SiLU, residue, sparse tails]
---

# A 4096-entry gate alphabet on six Q10 streams

[The reconstruction](../../bench/akita-opening-chain/research/qwen-translations/README.md) checked every live gate and validated the activation against the 513 integer entries throughout the 14-bit domain. It compared the centered residue from the original product and its carry with the one computed from the translated gate and u mod 16. Every result agreed. [The data](../../bench/akita-opening-chain/results/qwen-translations/qwen.csv) include SHA-256 digests of the input portions.

| Fixture | Positions | Gate sites | Below −2032 | At or above 2032 | Up outside signed 16 bits |
|---|---:|---:|---:|---:|---:|
| p54-jp | 26 | 2,236,416 | 40 | 7 | 153 |
| p54-en | 27 | 2,322,432 | 33 | 7 | 131 |
| p54 | 54 | 4,644,864 | 79 | 7 | 242 |
| p216 | 216 | 18,579,456 | 75 | 7 | 779 |
| p1024 | 1024 | 88,080,384 | 100 | 7 | 3,894 |
| p1001 | 1024 | 88,080,384 | 484 | 7 | 4,082 |

The central region leaves two classes of 16 keys, one per side. All six streams reached a maximum gate of 4235. The exception counts differed even at the same sequence length. Among all 203,943,936 positions, 853 used an outer class. For a 1024-position, 28-layer Q10 request a linearized index needs 27 bits. A sign and a 9-bit shift index bring the packed record to 37 bits before framing. On p1001 those records would take 2271 bytes if concatenated and rounded up together. They disclose branch information. The requests overlap. This is a reconstruction and a size calculation on the observed inputs. It neither proves a universal bound on list size nor measures the cost of another Akita proof.
