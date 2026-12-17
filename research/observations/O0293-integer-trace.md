---
id: O0293
from: [I0590, F3943, F3944, F3949, O0292, E04192, E04195]
keywords: [integer trace, CUDA, centered padding, H100, arena reservation, vocabulary capacity]
---

# Decoding the first pair from the integer trace removed 7.05 GiB

The [trace pair kernel](../../qwen3-proof/device/linear.cuh) decodes each logical value from its integer plane twice, once for the first round message and once after the challenge. It keeps the coefficient array through the sparse updates. Values on padded indices include the logical bias even where both initial coefficients vanish. Plane authentication still reads the physical signed values separately.

In the 1024-source, 1001-target split run on one H100 the [temporary high water mark](../../bench/akita-opening-chain/results/qwen3-device/run55/setup.csv) fell from 28,968,852,736 to 21,402,328,320 bytes. The difference is the size of the eliminated field array. The [reservation during replay](../../bench/akita-opening-chain/results/qwen3-device/run55/replay.csv) was 55,733,911,552 bytes. Median trace and complete times were 66.180 and 940.658 ms, versus 69.685 and 948.482 in [the earlier run](O0292-parallel-openings.md). The timings are from separate leases, so the space reduction is the clearer result.

The [reader](../../bench/akita-opening-chain/results/qwen3-device/run55/verified.csv) verified the five previous byte-identical packets and two new synthetic histories with 16 and 17 sources. The latter reports matched integer reference inference. The concurrent graph rejected [six malformed requests](../../bench/akita-opening-chain/results/qwen3-device/run55/rejected.csv) before a successful replay.

The [synthetic grid](../../bench/akita-opening-chain/research/qwen3-device/shapes.py) stopped at the next point. Both [33-source replays](../../bench/akita-opening-chain/results/qwen3-device/run55/capacity.csv) returned code 20 and zero bytes. With a fixed projection step of 786432, replaying the CPU states required 1,266,857 additional exact comparisons before including the 660 leaders. The edge budget is 262,144. The successful subset of the grid cannot establish coverage of the larger shapes.
