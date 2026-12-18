---
id: O0403
from: [I0289, I0749, F5567, F5568, F5569, F5570, F5571, F5572, F5573, O0402, E05328]
keywords: [mixed terminal, H100, reflected prefix, scalar lookup, low rank, weighted sibling, Q4Head38]
---

# A scalar last transition and three prefix moments reduce 4B lookup by 25 ms

[Run 114](../../bench/akita-opening-chain/results/qwen3-4b/run114/warmed.csv) uses the same frozen integer function, model root and H100 configuration as [O0402](O0402-release.md). Test Q4Head38 in two opposite orders. Each row has one process per direction, with history and space as warmups and the next three history replays contributing to each median. Each history covers 1024 source positions and 1001 predictions. The author includes proof serialization and return, with the same single wait as before.

| Last transition | Lookup ms | Complete ms | Predictions/s |
|---|---:|---:|---:|
| Two-coordinate Q4Head37 in run 113 | 290.14 / 290.15 | 987.02 / 986.95 | 1014 / 1014 |
| Scalar, direct cross terms | 279.88 / 279.84 | 979.41 / 978.30 | 1022 / 1023 |
| Scalar, fused parents and saved products | 270.23 / 270.23 | 968.83 / 968.80 | 1033 / 1033 |
| Scalar, fused with prefix correction | 265.07 / 264.99 | 963.04 / 963.44 | 1039 / 1039 |

The [CUDA trial](../../bench/akita-opening-chain/research/qwen3-4b/scalar-leaf.patch) replaces the last paired transition in each of five slabs. The fused version writes compact keys and the first parent pair at the same time. It retains a product of the two weights. The final version suppresses those products on the big causal rectangles. It performs two length-256 scans for each head and key-pair parity. Each scan accumulates three fields, with a separate product where a pair straddles the diagonal. The layout uses the same 26 GiB arena. Device allocation delta stayed 46315601920 bytes.

The two added correction fields per slab replace two outgoing fields. Both domains have 7734 application fields. The [new reader](../../bench/akita-opening-chain/research/qwen3-4b/reader114.patch) uses one fresh multiplier for the mixed terminal and propagates it into both the sparse dictionary and live terms, with the exceptional mask applied only to live weights. Measured size changes by −50 bytes on history and +42 on space, in the native opening. The new domain changes the challenge searches as well. The differences between the three new schedules are controlled for those draws.

Both test inputs give the same [bytes](../../bench/akita-opening-chain/results/qwen3-4b/run114/packets.sha256) across the six processes. History verifies all 1001 predictions, with a [three-worker median](../../bench/akita-opening-chain/results/qwen3-4b/run114/reader-phases.csv) of 19.200 ms over four measured passes. The [reader controls](../../bench/akita-opening-chain/results/qwen3-4b/run114/reader.log) reject all twenty targeted edits to the cross terms and final scalar children, in addition to the earlier controls. The [eleven isolated edits](../../bench/akita-opening-chain/results/qwen3-4b/run114/native.log) also fail. The conditional projection charge in F5569 is one field unit higher per changed layer. This is a local comparison with fixed primary claims and honest continuation checks. It does not resolve the whole-system security target.
