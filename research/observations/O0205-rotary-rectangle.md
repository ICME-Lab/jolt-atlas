---
id: O0205
from: [I0110, I0150, I0165, I0169, I0491, I0492, I0493, F3345, F3346, F3347, F3348, F3349, F3350, F3351, O0203, O0204, E03506, E03507, E03508, E03513]
keywords: [Qwen3 Q10, rotary embedding, Gaussian image, normalization remainder, short projection, range occurrence, signed filters]
---

# Combining the exact rotation with a loose head bound on ten inputs

For the [same requests](O0203-short-rectangle.md), recompute all 28 layers and 16 attention heads. Check the two exact Q10 roundings, the inverse relation, gains for all 24 Q/K heads and the eight V energies per position. Replay the [older attention statistics](../../bench/akita-opening-chain/results/attention/quotient.csv) for the nine overlapping cases and include the 1001-prediction prefix. The largest [X and V energies](../../bench/akita-opening-chain/results/rotary-rectangle/layers.csv) were 192706983752 and 112621702511, below 2⁴⁶. The largest mean slack was 34913. For each of 128 distinct long-input rotations the [Gaussian classes](../../bench/akita-opening-chain/results/rotary-rectangle/classes.csv) coincide exactly with the image of all 256 pairs modulo 16. Of 1572864 pairs per layer at 1024 positions, 519192 have identically zero rotation remainder.

Compute a signed convolution on blocks of eight heads. Record X, Y, Z, V and output O, 336 [blocks](../../bench/akita-opening-chain/results/rotary-rectangle/filters.csv) per case. All 20 failures at K=31473663 were on X. The peak coefficient magnitude of 39969239 passes the [128-wide bound](../intents/I0493-rotary-rectangle.md). This is one deterministic sample per block. A repeat matched all digests. Only X, Z, V and O need projections in the proposed arithmetic, giving 252 blocks.

At 1024 positions, counting all layers and the existing packed gaps, the 968884224 original occurrences become 440401920 ordinary occurrences plus 23628582 grouped normalization highs and 14456064 grouped rotation remainders. The total is 478486566. With two range words per late coefficient the result is 479711790. Alternatively four public bytes per coefficient take 2450448 bytes. Constructing the filtered answers by sparse shifts costs 10272374784 signed additions. Across all ten inputs the [live counts](../../bench/akita-opening-chain/results/rotary-rectangle/prices.csv) before and after, including those extra private range words, are 7955713920 and 3914732498.

These are scalar-equivalent positions before layout padding. The short cases count 8T² gap positions per layer as a shape convention. The [replay](../../bench/akita-opening-chain/research/rotary-rectangle/README.md) omits separate norm rows, any new V checks, slot proofs, histogram products, binding and opening costs. Typed and ordinary products may have different costs. No full proof or runtime gain has been established.
