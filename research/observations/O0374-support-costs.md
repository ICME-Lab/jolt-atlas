---
id: O0374
from: [I0714, I0716, I0717, I0718, F5404, F5410, F5411, F5412, F5413, F5414, F5417, F5424, F5427, F5433, F5434, E05148, E05149, E05153, E05155, E05156, E05157]
keywords: [Walsh choice, shared support, key count, integer normalization, transposed read, challenging slot]
---

# Support and response costs for a repeated 1024-channel normalizer

Run `python3 -B analysis/transfer/key_costs.py` in the research directory. The [script](../analysis/transfer/key_costs.py) uses exact integers and includes a synthetic check of 1048576 coordinates. Counts concern the fixed-data arithmetic of [the one-product comparison](../intents/I0716-joint-projection.md).

## Parameter choices

Take P = 2^64−59, Q = P² and n rows of 1024 sites. For tags of size d, choose the least M with binom(M,d) ≥ 1024n and the least positive b satisfying

```text
2^ℓ (2^d−1)^b Q ≤ 2 (2^d)^b.
```

This keeps the local bound at most 3/Q including the fresh answer check. The support uses Mb independent bits. Each response takes two 14-bit addresses. For d = 1,2 use the endpoint maps with honest radii L = 67108862,33554431. For d ≥ 3 take the plain affine map with L = 16383·2^(13−d). The full extraction budget uses the unconditional radius, one larger for d=1.

The fixed column uses ℓ = 0 with 262656n ≤ 2L. The signed column uses the largest power of two n found under b·n·67371520 ≤ (2L)² and one Walsh label per site, ℓ = log₂(1024n). Neither capacity is a necessary bound.

| d | Fixed n | Fixed b | Fixed M | Fixed bits | Signed n | Signed b | Signed M | Signed bits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 511 | 127 | 523264 | 66454528 | 1048576 | 157 | 1073741824 | 168577466368 |
| 2 | 255 | 306 | 724 | 221544 | 131072 | 372 | 16385 | 6095220 |
| 3 | 127 | 660 | 94 | 62040 | 16384 | 784 | 467 | 366128 |
| 4 | 63 | 1364 | 37 | 50468 | 2048 | 1590 | 86 | 136740 |
| 5 | 31 | 2773 | 23 | 63779 | 256 | 3166 | 34 | 107644 |
| 6 | 15 | 5590 | 18 | 100620 | 32 | 6250 | 20 | 125000 |

At a common n of 1024, choose the smallest ℓ satisfying b·μ·n·67371520 ≤ (2L)² with μ = ceil(1024n/2^ℓ). The number of range positions is 2·1024n + 3n + 2b. This counts one 14-bit and one 16-bit coordinate per site, three row words and two words per answer. The index itself is ℓ unrestricted bits. No assertion about proof bytes follows from this accounting.

| d | ℓ | μ | b | M | Support bits | Range positions | Site-slot pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 1024 | 137 | 1048576 | 143654912 | 2100498 | 143654912 |
| 2 | 13 | 128 | 338 | 1449 | 489762 | 2100900 | 354418688 |
| 3 | 16 | 16 | 743 | 186 | 138198 | 2101710 | 779091968 |
| 4 | 19 | 2 | 1569 | 73 | 114537 | 2103362 | 1645215744 |

The full independent draws also include n row weights, one interpolation point and b answer weights in the evaluation field. The d=2 example adds 1363 field elements, or 174464 bits of nominal 128-bit storage. Uniform sampling cost depends on the sampler. The prover supplies a curvature in that field and fixes the parity correction before the supports. The signed choices and replies may depend on all supports. These quantities exclude challenges and authentication for the rest of a protocol. Range positions omit the arithmetic cost of evaluating table outputs, constraints on retained sites and sumcheck.

## Synthetic stress case for d=2

Use divisor 800000000 and a vector h with 512 copies of 256 followed by 512 of 257. At X = dh−d/2 all rows hit the absolute and squared mass bounds. Change one 257 to 256 in the last row before forming X and add floor(256d/257) to X at the next site. The nearest vector is h at both d and d−1. The script checks both signed scores, obtaining (0,134480384) for ordinary rows and (−274,134479597) in the last row. The global parity is odd.

Use the first 1048576 distinct two-subsets in lexicographic order. With Python Random seed 5434 take 337 bits per key and force one additional all-true slot. This creates a difficult deterministic instance and is outside the uniform distribution used to count bad draws. Group consecutive sites by 128. For each bit, choose the common sum half on equality of energies. The 13-bit index is 7631. Initial bucket energy 1466917675199130 decreases to 105294408923874.

The all-true response changes from 134479871 with constant positive signs to −1. The 338 chosen responses range from −1060134 to 879959. Every pair decodes to the intended integer. A separate weighted read using 8-slot subset tables, the unexpanded intersections and the parity of the selected Walsh index against each bucket agrees exactly as an integer. Before halving the common total is 10526889675862476427 modulo P. The corrected half read also agrees modulo P.

This exercise checks the response path on two distinct row templates. It measures neither a distribution of real model data nor GPU speed, quality or the security of a deployed system.
